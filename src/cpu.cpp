#include "columns.hpp"
#include "batch.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <omp.h>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace streamreach {
namespace {

// The large random-access field benefits from fewer TLB misses. Restrict
// this optional hint to entire pages contained within our own allocation.
void prefer_large_pages(Node* nodes, size_t count) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    // Leave room for the states, the reader and a new NumPy output.
    // Asking for huge pages across a multi-gigabyte field can stall
    // subsequent allocations when contiguous memory is scarce.
    constexpr size_t cap = size_t(1) << 29; // 8 GiB in 16-byte nodes
    count = std::min(count, cap);
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || count < 131072) return;
    uintptr_t mask = uintptr_t(page - 1);
    uintptr_t lo = (reinterpret_cast<uintptr_t>(nodes) + mask) & ~mask;
    uintptr_t hi = reinterpret_cast<uintptr_t>(nodes + count) & ~mask;
    if (hi > lo) madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_HUGEPAGE);
#else
    (void)nodes;
    (void)count;
#endif
}

#ifndef SR_VECTORIZE
using Pack = Node;
inline Pack load(Node a) {
    return a;
}
template <class T> inline T unpack(Pack a) {
    return a;
}
inline Pack blend(Pack a, Pack b, float t) {
    return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z),
            a.guard + t * (b.guard - a.guard)};
}
#endif

inline void prefetch_pair(const Node* a) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(a, 0, 2);
    __builtin_prefetch(a + 1, 0, 2);
#else
    (void)a;
#endif
}

struct Neighborhood {
    const Node* origin;
    float x, y, z;
};

template <int Dim> struct CpuSampler {
    Grid grid;
    const uint16_t* states;
    float threshold2;
    const Node* nodes;
    ptrdiff_t line, plane_size;

    inline Pack plane(const Node* p, float x, float y) const {
        Pack a = blend(load(p[0]), load(p[1]), x);
        p += line;
        Pack b = blend(load(p[0]), load(p[1]), x);
        return blend(a, b, y);
    }

    inline void prefetch(const Node* a) const {
        prefetch_pair(a);
        prefetch_pair(a + line);
        if constexpr (Dim == 3) {
            prefetch_pair(a + plane_size);
            prefetch_pair(a + plane_size + line);
        }
    }

    template <bool Prefetch> inline Neighborhood locate_local(Position p, Position shift) const {
        auto x = local_axis(p.x, shift.x);
        auto y = local_axis(p.y, shift.y);
        auto z = local_axis(p.z, shift.z);
        const Node* a = nodes + int(z.index) * plane_size + int(y.index) * line + int(x.index);
        if constexpr (Prefetch) prefetch(a);
        return {a, x.fraction, y.fraction, z.fraction};
    }
    inline Node sample_local(Position p, Position shift) const {
        return interpolate(locate_local<false>(p, shift));
    }
    template <bool Prefetch> inline Neighborhood locate(Position p) const {
#ifdef SR_VECTORIZE
        auto coords = load(p);
        auto base = xsimd::floor(coords);
        auto lower = xsimd::to_int(base);
        Cell cell{lower.get(0), lower.get(1), Dim == 3 ? lower.get(2) : 0};
        auto offset = unpack<Position>(coords - base);
#else
        Cell cell{int(std::floor(p.x)), int(std::floor(p.y)), Dim == 3 ? int(std::floor(p.z)) : 0};
        Position offset{p.x - cell.x, p.y - cell.y, p.z - cell.z, 0.f};
#endif
        const Node* a = nodes + (cell.z * plane_size + cell.y * line + cell.x);
        if constexpr (Prefetch) prefetch(a);
        return {a, offset.x, offset.y, offset.z};
    }

#ifdef SR_VECTORIZE
    template <class Pair> inline Node pair_interpolate(const Neighborhood& c) const {
        // Read adjacent x nodes together, interpolate y and z for both,
        // then combine the halves across x. Use this only on 8-lane SIMD.
        auto pair = [](const Node* p) {
            alignas(32) float data[8];
            std::memcpy(data, p, sizeof(data));
            return Pair::load_aligned(data);
        };
        auto rows = [&](const Node* p) {
            Pair lo = pair(p);
            return lo + Pair(c.y) * (pair(p + line) - lo);
        };
        Pair value = rows(c.origin);
        if constexpr (Dim == 3) value += Pair(c.z) * (rows(c.origin + plane_size) - value);
        alignas(32) float tmp[8];
        value.store_aligned(tmp);
        return unpack<Node>(blend(Pack::load_aligned(tmp), Pack::load_aligned(tmp + 4), c.x));
    }
#endif

    inline Node interpolate(const Neighborhood& c) const {
#ifdef SR_VECTORIZE
        using Pair = xsimd::make_sized_batch_t<float, 8>;
        if constexpr (!std::is_void_v<Pair>) return pair_interpolate<Pair>(c);
#endif
        auto low = plane(c.origin, c.x, c.y);
        if constexpr (Dim == 2) return unpack<Node>(low);
        auto high = plane(c.origin + plane_size, c.x, c.y);
        return unpack<Node>(blend(low, high, c.z));
    }

    inline Node sample(Position p) const { return interpolate(locate<false>(p)); }

    inline Node at(Cell c) const { return nodes[c.z * plane_size + c.y * line + c.x]; }
};

template <class Cache> struct QueuedRay {
    State state;
    size_t id;
    int left;
    float h;
    PathHistory<Cache> history;
};

// Keep rare boundary and restart handling outside the SIMD loop.
#if defined(__GNUC__) || defined(__clang__)
#define SR_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define SR_NOINLINE __declspec(noinline)
#else
#define SR_NOINLINE
#endif

// Each thread advances a group by one refill interval, then replaces
// retired rays from the tail. Probe intervals can span multiple refills.
// The budget left on each ray determines when it reaches a probe.
template <int Dim, class Cache, bool Local> struct Packet {
    static constexpr int lanes = 64;
    static constexpr int capacity = 2 * lanes;
    const CpuSampler<Dim>& field;
    const Options& opt;
    uint16_t* out;
    Cache memo;
    using Ray = QueuedRay<Cache>;
    static constexpr bool fine = std::is_same_v<Cache, Guide>;
    Ray jobs[capacity];
    int active = 0;

    Packet(const CpuSampler<Dim>& field, const Options& opt, uint16_t* out, Cache memo)
        : field(field), opt(opt), out(out), memo(memo) {}

    // Long fine intervals can leave many lanes idle near a terminal.
    // Refill at subintervals but keep probe timing relative to each seed.
    int refill_interval() const {
        if (!memo.data) return 32;
        if constexpr (std::is_same_v<Cache, Guide>) return smaller(64, opt.reuse);
        return opt.reuse;
    }
    bool probe_due(int left) const {
        if (!memo.data) return false;
        if constexpr (std::is_same_v<Cache, Guide>)
            return !((opt.max_steps - left) & (opt.reuse - 1));
        return true;
    }
    void run(int minimum = 0) {
#ifdef SR_VECTORIZE
        // Fine predictions are relative to the rounded position. The
        // limits in push() apply without additional coordinate rounding.
        if (fine || opt.step <= .375f)
            process_batches<true>(minimum);
        else
            process_batches<false>(minimum);
#else
        process_scalar(minimum);
#endif
    }

    inline void retire(int i, int& count, int hit) {
        const Ray& r = jobs[i];
        if (hit > 0) out[r.id] |= uint16_t(hit << (r.h < 0.f ? 8 : 0));
        jobs[i] = jobs[--count];
    }

#ifdef SR_VECTORIZE
    using Block = RayBlock<Dim, lanes, fine, Local>;
    using Batch = typename Block::Batch;

    void drop(Block& rays, int i, int& count, int hit) {
        retire(i, count, hit);
        if (i < count) rays.move(i, count);
    }

    // Revisit only lanes near absorbing voxels or needing a restart.
    // Test from high to low so a swap never overwrites a pending check.
    template <class... Error>
    SR_NOINLINE void check_events(Block& rays, int start, int& count, Batch x, Batch y, Batch z,
                                  unsigned bits, unsigned retry, Error... errors) {
        alignas(64) float low[3][Block::width];
        if constexpr (Local) {
            static_assert(sizeof...(Error) == 3);
            int axis = 0;
            (errors.store_aligned(low[axis++]), ...);
        }
        alignas(64) float px[Block::width], py[Block::width], pz[Block::width];
        x.store_aligned(px);
        y.store_aligned(py);
        z.store_aligned(pz);
        for (int i = smaller(start + Block::width, count) - 1; i >= start; --i) {
            int lane = i - start;
            if (!(bits & (1u << lane))) continue;
            Position p{px[lane], py[lane], pz[lane], 0.f};
            int hit;
            Position error{};
            if constexpr (Local) error = {low[0][lane], low[1][lane], low[2][lane], 0};
            if (retry & (1u << lane)) {
                State state{p, {}, {}, error};
                if constexpr (Local)
                    hit = restart_local<Dim>(field, state, jobs[i].h, opt.outside);
                else
                    hit = restart<Dim>(field, state, jobs[i].h, opt.outside);
                if (hit < 0) rays.put(i, state, jobs[i].h);
            } else if constexpr (Local)
                hit = cross_local<Dim>(field.grid, field.states, p, error, rays.p.get(i),
                                       rays.correction.get(i), opt.outside);
            else
                hit = cross_segment<Dim>(field.grid, field.states, p, rays.p.get(i), opt.outside);
            if (hit >= 0) drop(rays, i, count, hit);
        }
    }

    void prefetch_memo(const Block& rays, int count) const {
#if defined(__GNUC__) || defined(__clang__)
        if constexpr (std::is_same_v<Cache, Memo>) {
            if (!memo.data) return;
            for (int i = 0; i < count; ++i) {
                Cell c = probe_cell(memo, rays.p.get(i));
                __builtin_prefetch(memo.data + index(memo.shape, c), 0, 3);
            }
        }
#else
        (void)rays;
        (void)count;
#endif
    }

    // Keep the state of surviving lanes in component arrays between
    // probes. jobs holds the seed, remaining budget and probe history.
    // Only incoming and outgoing lanes need a layout conversion.
    template <bool Small> void process_batches(int minimum) {
        Block rays;
        const int interval = refill_interval();
        const int tail = opt.max_steps % interval;
        int live = 0;
        while (active > minimum) {
            const int initial = smaller(active, lanes);
            int count = initial;
            for (int i = live; i < count; ++i) {
                auto& r = jobs[i];
                if constexpr (fine)
                    rays.put(i, r.state, r.h, r.history.change);
                else
                    rays.put(i, r.state, r.h);
            }
            for (int j = 1; j <= interval && count; ++j) {
                // Pad a partial batch with a live state for safe loads.
                // Only indices below count can publish or retire a ray.
                int padded = (count + Block::width - 1) & -Block::width;
                for (int i = count; i < padded; ++i) rays.move(i, count - 1);
                rays.gather(field, padded, opt.step);
                for (int i = padded - Block::width; i >= 0; i -= Block::width) {
                    auto check = [&](Batch px, Batch py, Batch pz, unsigned bits, unsigned retry,
                                     auto... errors) {
                        check_events(rays, i, count, px, py, pz, bits, retry, errors...);
                    };
                    rays.template advance<Small>(i, field.threshold2, check);
                }
                // All ages differ by multiples of the interval. An
                // incomplete last interval can expire only at this step.
                if (j == tail) {
                    for (int i = count - 1; i >= 0; --i)
                        if (jobs[i].left == tail) drop(rays, i, count, 0);
                }
            }
            prefetch_memo(rays, count);
            for (int i = count - 1; i >= 0; --i) {
                Ray& r = jobs[i];
                r.left -= interval;
                int hit = -1;
                if (probe_due(r.left))
                    hit = probe<Dim>(memo, field.grid, r.history, rays.p.get(i),
                                     probe_data<Cache, Local>(rays.state(i)), r.h < 0.f, opt);
                if (hit >= 0 || !r.left) drop(rays, i, count, hit);
            }
            live = count;
            refill(initial, count);
        }
        for (int i = 0; i < live; ++i) {
            jobs[i].state = rays.state(i);
            if constexpr (fine) jobs[i].history.change = rays.change.get(i);
        }
    }
#endif

    void refill(int initial, int count) {
        int removed = initial - count;
        int take = smaller(removed, active - initial);
        for (int i = 0; i < take; ++i) jobs[count + i] = jobs[active - take + i];
        active -= removed;
    }

#ifndef SR_VECTORIZE
    void process_scalar(int minimum) {
        alignas(64) Node samples[lanes];
        alignas(64) Neighborhood pending[lanes];
        // Even independent paths benefit from periodically filling holes.
        const int interval = refill_interval();
        while (active > minimum) {
            const int initial = smaller(active, lanes);
            int count = initial;
            for (int j = 1; j <= interval && count; ++j) {
                for (int i = 0; i < count; ++i) {
                    const auto& s = jobs[i].state;
                    if constexpr (Local)
                        pending[i] = field.template locate_local<true>(s.p, s.mid);
                    else
                        pending[i] = field.template locate<true>(s.mid);
                }
                for (int i = 0; i < count; ++i) samples[i] = field.interpolate(pending[i]);
                // Swap in lanes that already advanced during this iteration.
                for (int i = count - 1; i >= 0; --i) {
                    Ray& ray = jobs[i];
                    int hit = push<Dim, Local>(field, ray.state, samples[i], ray.h, opt.outside,
                                               &ray.history);
                    if (hit >= 0 || (jobs[i].left == j && j < interval)) retire(i, count, hit);
                }
            }
            // Include a scheduled probe that lands exactly on the budget.
            for (int i = count - 1; i >= 0; --i) {
                Ray& r = jobs[i];
                r.left -= interval;
                int hit = -1;
                if (probe_due(r.left))
                    hit = probe<Dim>(memo, field.grid, r.history, r.state.p,
                                     probe_data<Cache, Local>(r.state), r.h < 0.f, opt);
                if (hit >= 0 || !r.left) retire(i, count, hit);
            }
            refill(initial, count);
        }
    }
#endif

    void enqueue(Cell seed, size_t id, Prediction pred, uint64_t& traces) {
        out[id] = pred.value;
        if (pred.missing & forward_bits) {
            submit(seed, id, opt.step);
            ++traces;
        }
        if (pred.missing & backward_bits) {
            submit(seed, id, -opt.step);
            ++traces;
        }
    }

    inline void submit(Cell c, size_t idx, float h) {
        State s = initialize<Local>(c, field.at(c), h);
        jobs[active++] = {s, idx, opt.max_steps, h, start_history<Cache>(s)};
        if (active == capacity) run(lanes);
    }
};

#undef SR_NOINLINE

// On the last level it is common for a whole row segment to have the
// same answer. Check all its parent boxes together. Consecutive boxes
// overlap, so unanimous boxes on the whole segment imply the same label
// in every box. A single uncertain box sends us to the per-seed logic.
constexpr int strip_width = 16;

template <int Dim>
inline bool fill_strip(Grid g, Memo memo, Cell first, const uint16_t* state, uint16_t* out) {
    // Called at even x, with the last coordinate of each axis excluded.
    Cell lo{first.x / 2, first.y / 2, first.z / 2};
    const uint32_t* base = memo.data + index(memo.shape, lo);
    if ((*base & both_whole) != both_whole) return false;
    bool my = first.y & 1, mz = Dim == 3 && (first.z & 1);
    bool wide = memo.offset != 0.f;
    const int line = memo.shape.nx;
    const size_t plane = size_t(line) * memo.shape.ny;
    unsigned bad = 0;
    for (int k = 0; k <= int(wide && mz); ++k) {
        for (int j = 0; j <= int(wide && my); ++j) {
            const uint32_t* row = base + j * line + k * plane;
            for (int i = 0; i <= strip_width / 2; ++i)
                bad |= (row[i] ^ both_whole) & (both_whole | rotation_mask);
        }
    }
    if (bad) return false;
    size_t start = index(g, first);
    const uint16_t pair = uint16_t(*base);
    auto put = [&](int i) {
        uint16_t v = state[start + i];
        out[start + i] = v ? uint16_t((v & 255) * 257u) : pair;
    };
    if (my || mz) {
        for (int i = 0; i < strip_width; ++i) put(i);
    } else {
        // Do not overwrite parents. Other threads may still read them.
        for (int i = 1; i < strip_width; i += 2) put(i);
    }
    return true;
}

template <int Dim> class CpuEngine final : public Engine {
    Grid g;
    int threads;
    float threshold2;
    ptrdiff_t line, plane_size;
    std::unique_ptr<Node[]> nodes;
    std::unique_ptr<uint16_t[]> states;

    // Extend the field by clamping the two-node padding on each side.
    // The grid ends at a half cell and predicted samples can extend a
    // further 1.25 cells. Linear interpolation needs the next higher node.
    void fill_halo() {
        for (int z = 0; z < g.nz; ++z) {
            Node* plane = nodes.get() + (Dim == 3 ? z + 2 : 0) * plane_size;
            for (int j = 0; j < 2; ++j) {
                std::copy_n(plane + 2 * line, line, plane + j * line);
                std::copy_n(plane + (g.ny + 1) * line, line, plane + (g.ny + j + 2) * line);
            }
        }
        if constexpr (Dim == 3) {
            Node* base = nodes.get();
            for (int k = 0; k < 2; ++k) {
                std::copy_n(base + 2 * plane_size, plane_size, base + k * plane_size);
                std::copy_n(base + (g.nz + 1) * plane_size, plane_size,
                            base + (g.nz + k + 2) * plane_size);
            }
        }
    }

public:
    CpuEngine(const Input& input, int requested)
        : g(input.grid), threads(requested ? requested : omp_get_max_threads()),
          threshold2(input.min_speed * input.min_speed), line(g.nx + 4),
          plane_size(line * (g.ny + 4)), states(new uint16_t[g.size()]) {
        size_t count = plane_size * (Dim == 3 ? g.nz + 4 : 1);
        nodes.reset(new Node[count]);
        prefer_large_pages(nodes.get(), count);
        pack<true>(input);
    }

    void update(const Input& input, int) override { pack<false>(input); }

    template <bool First> void pack(const Input& input) {
        const auto* tags = input.regions;
        Coverage coverage{};
#pragma omp parallel num_threads(threads) if (g.size() >= 32768)
        {
            Coverage local{};
#pragma omp for collapse(2) schedule(static) nowait
            for (WorkIndex iz = 0; iz < g.nz; ++iz) {
                for (int y = 0; y < g.ny; ++y) {
                    int z = int(iz);
                    size_t row = index(g, {0, y, z});
                    Node* target =
                        nodes.get() + (Dim == 3 ? z + 2 : 0) * plane_size + (y + 2) * line + 2;
                    auto row_of = [&](int d) {
                        return input.velocity[d] + y * input.strides[d][1] +
                               z * input.strides[d][2];
                    };
                    auto vx = row_of(0), vy = row_of(1), vz = Dim == 3 ? row_of(2) : nullptr;
                    const float my = input.metric[1][y];
                    const float mz = Dim == 3 ? input.metric[2][z] : 0.f;
                    for (int x = 0; x < g.nx; ++x) {
                        size_t i = row + x;
                        // The guard depends only on the terminal geometry.
                        // The state and lattice coverage depend on this field.
                        float guard =
                            First ? guard_value<Dim>(g, {x, y, z}, i, tags) : target[x].guard;
                        target[x] = prepare_node(vx[x * input.strides[0][0]] * input.metric[0][x],
                                                 vy[x * input.strides[1][0]] * my,
                                                 Dim == 3 ? vz[x * input.strides[2][0]] * mz : 0.f,
                                                 guard, tags[i], threshold2, states[i]);
                        if (states[i] != stationary) {
                            auto& bin = local.bins[tags[i]];
                            bin = std::max(bin, lattice_limit(g, {x, y, z}));
                        }
                    }
                    target[-2] = target[-1] = target[0];
                    target[g.nx] = target[g.nx + 1] = target[g.nx - 1];
                }
            }
#pragma omp critical(streamreach_coverage)
            {
                for (int i = 0; i < 256; ++i)
                    coverage.bins[i] = std::max(coverage.bins[i], local.bins[i]);
            }
        }
        max_stride = coverage.limit(g);
        has_terminals = coverage.has_terminals();
        fill_halo();
    }

    CpuSampler<Dim> sampler() const {
        return {g,          states.get(),
                threshold2, nodes.get() + (Dim == 3 ? 2 * plane_size : 0) + 2 * line + 2,
                line,       plane_size};
    }

    uint64_t solve_columns(const Options& opt, int axis, const uint8_t* mask,
                           uint16_t* out) const override {
        ColumnGrid shape(g, axis);
        size_t n = shape.count();
        std::unique_ptr<Column[]> columns(new Column[n]);
        Columns table{shape, columns.get(), states.get(), mask, out, threshold2};
        auto f = sampler();
        bool valid = true;
#pragma omp parallel for schedule(static) reduction(&& : valid)                                    \
    num_threads(threads) if (g.size() >= 32768)
        for (size_t i = 0; i < n; ++i) valid = valid && build_column(table, f, i);
        if (!valid) throw std::invalid_argument("index velocity varies along the requested axis");
        if (!opt.outside && !has_terminals) return 0;
        uint64_t traces = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : traces)                                \
    num_threads(threads) if (n >= 128)
        for (size_t i = 0; i < n; ++i) traces += solve_column(table, i, opt);
        return traces;
    }

    uint64_t solve_points(const Options& opt, const size_t* indices, size_t count,
                          uint16_t* out) const override {
        if (opt.refined) return points<Guide, true>(opt, indices, count, out);
        if (local_coordinates(g, opt.step)) return points<Memo, true>(opt, indices, count, out);
        return points<Memo, false>(opt, indices, count, out);
    }

    template <class Cache, bool Local>
    uint64_t points(const Options& opt, const size_t* indices, size_t count, uint16_t* out) const {
        const auto field = sampler();
        uint64_t traces = 0;
#pragma omp parallel num_threads(threads) reduction(+ : traces) if (count >= 256)
        {
            Packet<Dim, Cache, Local> packet{field, opt, out, {}};
#pragma omp for schedule(dynamic, 64) nowait
            for (size_t i = 0; i < count; ++i) {
                size_t id = indices[i];
                auto state = field.states[id];
                out[i] = uint16_t((state & 255u) * 257u);
                if (state) continue;
                Cell c = unflatten(g, id);
                packet.submit(c, i, opt.step);
                packet.submit(c, i, -opt.step);
                traces += 2;
            }
            packet.run();
        }
        return traces;
    }

    template <bool Local>
    void solve_row(const CpuSampler<Dim>& field, Level level, Memo memo,
                   Packet<Dim, Memo, Local>& packet, const uint8_t* mask, uint16_t* out,
                   uint64_t& traces, int first, int end, int y, int z) const {
        bool allow_strip =
            !level.first && level.step == 1 && !mask && y < g.ny - 1 && (Dim == 2 || z < g.nz - 1);
        for (int b = first; b < end; b += strip_width) {
            if (allow_strip && b + strip_width <= end && b + strip_width < g.nx &&
                fill_strip<Dim>(g, memo, {b, y, z}, field.states, out))
                continue;
            for (int x = b; x < smaller(b + strip_width, end); ++x) {
                Cell seed;
                size_t id;
                Prediction pred;
                if (!classify(g, level, memo, {x, y, z}, field.states, mask, out, seed, id, pred))
                    continue;
                packet.enqueue(seed, id, pred, traces);
            }
        }
    }

    template <int Axis> void agreement_pass(const uint16_t* input, uint16_t* result) const {
#pragma omp for collapse(2) schedule(static)
        for (WorkIndex z = 0; z < g.nz; ++z)
            for (int y = 0; y < g.ny; ++y) {
                size_t row = index(g, {0, y, int(z)});
                for (int x = 0; x < g.nx; ++x)
                    result[row + x] = agreement_line<Axis>(g, {x, y, int(z)}, row + x, input);
            }
    }

    uint64_t refine(const Options& opt, const uint8_t* mask, uint16_t* out) const {
        const auto field = sampler();
        std::unique_ptr<uint16_t[]> guide;
        if (opt.stride > 1) guide.reset(new uint16_t[g.size()]);
        uint64_t traces = 0;
#pragma omp parallel num_threads(threads) reduction(+ : traces) if (g.size() >= 4096)
        {
            // A barrier between axes publishes the previous pass. The
            // singleton z pass in 2D simply copies the result into guide.
            if (guide) {
                agreement_pass<0>(out, guide.get());
                agreement_pass<1>(guide.get(), out);
                agreement_pass<2>(out, guide.get());
            }
            Packet<Dim, Guide, true> packet{field, opt, out, {opt.reuse ? guide.get() : nullptr}};
            constexpr int tz = Dim == 3 ? 16 : 1;
#pragma omp for collapse(3) schedule(dynamic, 1) nowait
            for (WorkIndex first = 0; first < g.nz; first += tz)
                for (int y0 = 0; y0 < g.ny; y0 += 4)
                    for (int x0 = 0; x0 < g.nx; x0 += 32)
                        for (int z = int(first); z < smaller(g.nz, int(first) + tz); ++z)
                            for (int y = y0; y < smaller(g.ny, y0 + 4); ++y)
                                for (int x = x0; x < smaller(g.nx, x0 + 32); ++x) {
                                    Cell seed{x, y, z};
                                    size_t i = index(g, seed);
                                    auto pred = select_fine(i, field.states, mask, guide.get());
                                    packet.enqueue(seed, i, pred, traces);
                                }
            packet.run();
        }
        return traces;
    }

    uint64_t solve(const Options& opt, const uint8_t* mask, uint16_t* out) const override {
        if (!opt.refined) return hierarchy(opt, mask, out);
        auto traces = opt.stride > 1 ? hierarchy(survey(opt), mask, out) : 0;
        return traces + refine(opt, mask, out);
    }

    uint64_t hierarchy(const Options& opt, const uint8_t* mask, uint16_t* out) const {
        if (local_coordinates(g, opt.step)) return run<true>(opt, mask, out);
        return run<false>(opt, mask, out);
    }
    template <bool Local>
    uint64_t run(const Options& opt, const uint8_t* mask, uint16_t* out) const {
        const auto field = sampler();
        std::unique_ptr<uint32_t[]> cache;
        if (opt.stride > 1) cache.reset(new uint32_t[Level(g, 2, 2).shape.size()]);
        uint64_t traces = 0;
#pragma omp parallel num_threads(threads) reduction(+ : traces) if (g.size() >= 4096)
        {
#if defined(__linux__)
            // Sparse visits on the first lattice can fault many pages
            // of one large region concurrently. Give each thread a
            // contiguous part of a large result to touch before tiling.
            // Use one store per 4 KiB. All entries are later overwritten.
            if (g.size() >= (size_t(1) << 26) && threads > 1) {
                constexpr size_t spacing = 4096 / sizeof(uint16_t);
                const size_t count = g.size();
#pragma omp for schedule(static)
                for (size_t i = 0; i < count; i += spacing) out[i] = 0;
            }
#endif
            for (int step = opt.stride; step; step /= 2) {
                const Level level(g, step, opt.stride, opt.wide);
                Memo memo{};
                if (!level.first) {
                    memo = make_memo(g, step * 2, level.wide, cache.get());
#pragma omp for collapse(2) schedule(static)
                    for (WorkIndex z = 0; z < memo.shape.nz; ++z)
                        for (int y = 0; y < memo.shape.ny; ++y)
                            for (int x = 0; x < memo.shape.nx; ++x)
                                fill_memo<Dim, true>(field, memo, {x, y, int(z)}, out, mask);
                }
                Packet<Dim, Memo, Local> packet{field, opt, out, opt.reuse ? memo : Memo{}};
                // Keep nearby seeds together for field and cache locality.
                // On small parent levels shrink the slow dimension to
                // leave enough independent tiles for dynamic scheduling.
                constexpr int tx = 2 * strip_width, ty = 4;
                int tz = Dim == 3 ? 16 : 1;
                const Grid n = level.shape;
                const size_t tiles = size_t((n.nx + tx - 1) / tx) * ((n.ny + ty - 1) / ty);
                while (tz > 1 && tiles * ((n.nz + tz - 1) / tz) < 16u * omp_get_num_threads())
                    tz /= 2;
#pragma omp for collapse(3) schedule(dynamic, 1) nowait
                for (WorkIndex z0 = 0; z0 < level.shape.nz; z0 += tz) {
                    for (int y0 = 0; y0 < level.shape.ny; y0 += ty) {
                        for (int first = 0; first < level.shape.nx; first += tx) {
                            for (int z = int(z0); z < smaller(int(z0) + tz, level.shape.nz); ++z)
                                for (int y = y0; y < smaller(y0 + ty, level.shape.ny); ++y) {
                                    solve_row(field, level, memo, packet, mask, out, traces, first,
                                              smaller(first + tx, n.nx), y, z);
                                }
                        }
                    }
                }
                // Drain both directions before publishing this level.
                packet.run();
#pragma omp barrier
            }
        }
        return traces;
    }
};

} // namespace

std::unique_ptr<Engine> make_cpu(const Input& input, int threads) {
    if (input.grid.nz == 1) return std::make_unique<CpuEngine<2>>(input, threads);
    return std::make_unique<CpuEngine<3>>(input, threads);
}

#ifdef STREAMREACH_WITH_CUDA
// Measure the peak absolute component in index units. Scaling every
// component by the same power of two preserves the interpolated directions.
// Collapse any broadcast dimensions that the metric does not depend on.
float half_storage_scale(const Input& in, int requested) {
    Grid g = in.grid;
    int threads = requested ? requested : omp_get_max_threads();
    float peak = 0.f;
    for (int d = 0; d < (g.nz == 1 ? 2 : 3); ++d) {
        auto s = in.strides[d];
        const int nx = (s[0] || d == 0) ? g.nx : 1;
        const int ny = (s[1] || d == 1) ? g.ny : 1;
        const int nz = (s[2] || d == 2) ? g.nz : 1;
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads)                         \
    reduction(max : peak) if (size_t(nx) * ny * nz >= 32768)
        for (WorkIndex iz = 0; iz < nz; ++iz) {
            for (int y = 0; y < ny; ++y) {
                int z = int(iz);
                const float* src = in.velocity[d] + s[1] * y + s[2] * z;
                float row_peak = 0.f;
#pragma omp simd reduction(max : row_peak)
                for (int x = 0; x < nx; ++x) {
                    float v = std::abs(src[x * s[0]] * in.metric[d][d == 0 ? x : d == 1 ? y : z]);
                    // The full-precision packer discards invalid squared speeds.
                    if (v <= std::sqrt(FLT_MAX)) row_peak = std::max(row_peak, v);
                }
                peak = std::max(peak, row_peak);
            }
        }
    }
    // Leave one exponent of headroom for rounding in the half conversion.
    return std::ldexp(1.f, 14 - std::ilogb(std::max(peak, std::sqrt(FLT_MIN))));
}

void gather_components(const Input& in, size_t first, size_t count, float* dst, int requested) {
    Grid g = in.grid;
    int dim = g.nz == 1 ? 2 : 3;
    int threads = requested ? requested : omp_get_max_threads();
    size_t start_row = first / g.nx, end_row = (first + count + g.nx - 1) / g.nx;
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads) if (count >= 32768)
    for (int d = 0; d < dim; ++d) {
        for (size_t row = start_row; row < end_row; ++row) {
            size_t start = std::max(row * g.nx, first);
            size_t end = std::min((row + 1) * g.nx, first + count);
            Cell c = unflatten(g, start);
            auto stride = in.strides[d];
            const float* src = in.velocity[d] + c.x * stride[0] + c.y * stride[1] + c.z * stride[2];
            float* dest = dst + d * count + (start - first);
            for (ptrdiff_t x = 0; x < ptrdiff_t(end - start); ++x) dest[x] = src[x * stride[0]];
        }
    }
}
#endif

} // namespace streamreach
