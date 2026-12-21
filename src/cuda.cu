#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "columns.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace streamreach {
namespace {

void check(cudaError_t err, const char* op) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(op) + " failed: " + cudaGetErrorString(err));
}
#define SR_CUDA(expr) check((expr), #expr)

class DeviceScope {
    int saved, selected;

public:
    explicit DeviceScope(int device) : selected(device) {
        SR_CUDA(cudaGetDevice(&saved));
        if (saved != selected) SR_CUDA(cudaSetDevice(selected));
    }
    ~DeviceScope() {
        if (saved != selected) cudaSetDevice(saved);
    }
};

struct DeviceCoverage {
    Coverage lattice;
    unsigned lost;
};

struct Allocation {
    int device;
    cudaStream_t stream{};
    void* linear{};
    cudaArray_t array{};
    cudaTextureObject_t texture{};
    cudaTextureObject_t point_texture{};
    cudaSurfaceObject_t surface{};
    float* staging{};
    DeviceCoverage* coverage{};
    uint8_t* tags{};
    uint16_t* states{};
    uint16_t* output{};
    uint8_t* mask{};
    uint32_t* stable{};
    size_t stable_bytes{};
    unsigned long long* total{};

    explicit Allocation(int d) : device(d) {}
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;

    ~Allocation() {
        int saved;
        if (cudaGetDevice(&saved) != cudaSuccess) return;
        if (saved != device && cudaSetDevice(device) != cudaSuccess) return;
        if (stream) cudaStreamSynchronize(stream);
        if (texture) cudaDestroyTextureObject(texture);
        if (point_texture) cudaDestroyTextureObject(point_texture);
        if (surface) cudaDestroySurfaceObject(surface);
        if (array) cudaFreeArray(array);
        if (linear) cudaFree(linear);
        if (staging) cudaFree(staging);
        if (coverage) cudaFree(coverage);
        if (tags) cudaFree(tags);
        if (states) cudaFree(states);
        if (output) cudaFree(output);
        if (mask) cudaFree(mask);
        if (stable) cudaFree(stable);
        if (total) cudaFree(total);
        if (stream) cudaStreamDestroy(stream);
        if (saved != device) cudaSetDevice(saved);
    }
};

// The half texture widens to float4 on read. Use the same conversion
// explicitly with linear storage on grids that exceed texture limits.
__device__ ushort4 encode_half(Node v, float scale) {
    return make_ushort4(__half_as_ushort(__float2half_rn(v.x * scale)),
                        __half_as_ushort(__float2half_rn(v.y * scale)),
                        __half_as_ushort(__float2half_rn(v.z * scale)),
                        __half_as_ushort(__float2half_rn(v.guard)));
}

__device__ Node decode_half(ushort4 v) {
    return {__half2float(__ushort_as_half(v.x)), __half2float(__ushort_as_half(v.y)),
            __half2float(__ushort_as_half(v.z)), __half2float(__ushort_as_half(v.w))};
}

enum class Sampling { filtered, point, linear_memory };

template <int Dim, Sampling Method> struct Sampler {
    Grid grid;
    const uint16_t* states;
    float threshold2;
    cudaTextureObject_t texture;
    const void* linear;
    bool half_storage;

    __device__ __forceinline__ Node fetch(float x, float y, float z) const {
        // Both explicit interpolation paths call fetch at integer nodes.
        // Match the texture's clamped edges in ordinary device memory.
        if constexpr (Method == Sampling::linear_memory) {
            Cell c{max(0, min(int(x), grid.nx - 1)), max(0, min(int(y), grid.ny - 1)),
                   Dim == 3 ? max(0, min(int(z), grid.nz - 1)) : 0};
            size_t i = index(grid, c);
            if (half_storage) return decode_half(static_cast<const ushort4*>(linear)[i]);
            auto v = static_cast<const float4*>(linear)[i];
            return {v.x, v.y, v.z, v.w};
        }
        float4 v;
        if constexpr (Dim == 2)
            v = tex2D<float4>(texture, x + .5f, y + .5f);
        else
            v = tex3D<float4>(texture, x + .5f, y + .5f, z + .5f);
        return {v.x, v.y, v.z, v.w};
    }

    __device__ __forceinline__ Node blend(Node a, Node b, float t) const {
        return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.z + t * (b.z - a.z),
                a.guard + t * (b.guard - a.guard)};
    }

    __device__ __forceinline__ Node plane(float x, float y, float z, float dx, float dy) const {
        auto a = blend(fetch(x, y, z), fetch(x + 1, y, z), dx);
        auto b = blend(fetch(x, y + 1, z), fetch(x + 1, y + 1, z), dx);
        return blend(a, b, dy);
    }

    __device__ __forceinline__ Node at(Cell c) const { return fetch(c.x, c.y, c.z); }

    // Linear texture weights carry eight fractional bits. If an axial
    // drift is very small, repeatedly rounding toward the same plane
    // can keep a trajectory there indefinitely. Feed the rounding
    // remainder into the next filtered midpoint lookup.
    __device__ static float feedback(float x, float& error) {
        float at = nearbyintf((x + error) * 256.f) * (1.f / 256.f);
        error += x - at;
        return at;
    }

    __device__ __forceinline__ Node sample_step(Position p, Position& residual) const {
        if constexpr (Method == Sampling::filtered) {
            return fetch(feedback(p.x, residual.x), feedback(p.y, residual.y),
                         Dim == 3 ? feedback(p.z, residual.z) : 0.f);
        }
        return sample(p);
    }

    __device__ __forceinline__ Node sample_local(Position p, Position shift) const {
        auto x = local_axis(p.x, shift.x);
        auto y = local_axis(p.y, shift.y);
        auto z = local_axis(p.z, shift.z);
        auto lo = plane(x.index, y.index, z.index, x.fraction, y.fraction);
        if constexpr (Dim == 2) return lo;
        auto hi = plane(x.index, y.index, z.index + 1, x.fraction, y.fraction);
        return blend(lo, hi, z.fraction);
    }
    __device__ __forceinline__ Node sample(Position p) const {
        // Hardware filtering is fast but quantizes the fractional coordinates.
        // Independent paths and small steps use explicit float32 weights.
        if constexpr (Method == Sampling::filtered) return fetch(p.x, p.y, p.z);
        float x = floorf(p.x), y = floorf(p.y), z = floorf(p.z);
        auto lo = plane(x, y, z, p.x - x, p.y - y);
        if constexpr (Dim == 2) return lo;
        auto hi = plane(x, y, z + 1, p.x - x, p.y - y);
        return blend(lo, hi, p.z - z);
    }
};

// Limit temporary component buffers to at most 48 MiB.
constexpr uint32_t upload_nodes = 1u << 22;

// A tile contains a compact profile (unchanged across transfers) or
// a contiguous or interleaved slice of the full volume.
struct Channel {
    int begin, increment;
    Cell stride;

    __device__ int offset(int j, Cell c) const {
        return begin + j * increment + c.x * stride.x + c.y * stride.y + c.z * stride.z;
    }
};

struct Channels {
    Channel data[3];
};

// A contiguous profile with broadcast dimensions can be sent once.
// Other strided views use the bounded host gather.
template <int Dim> size_t contiguous_size(const Input& in, int channel) {
    const int lengths[] = {in.grid.nx, in.grid.ny, in.grid.nz};
    const auto* stride = in.strides[channel];
    size_t size = 1;
    for (int i = 0; i < Dim; ++i) {
        if (!stride[i]) continue;
        if (stride[i] != ptrdiff_t(size)) return 0;
        size *= lengths[i];
    }
    return size == in.grid.size() || size <= upload_nodes ? size : 0;
}

template <int Dim, class Pixel>
__device__ void store_node(cudaSurfaceObject_t surf, void* linear, Cell c, size_t i, Pixel v) {
    if (linear)
        static_cast<Pixel*>(linear)[i] = v;
    else if constexpr (Dim == 2)
        surf2Dwrite(v, surf, c.x * sizeof(Pixel), c.y);
    else
        surf3Dwrite(v, surf, c.x * sizeof(Pixel), c.y, c.z);
}

template <int Dim>
__global__ void pack(Grid g, cudaSurfaceObject_t surf, void* linear, uint16_t* states,
                     float threshold2, const float* metrics, const float* buffer,
                     const uint8_t* tags, size_t first, uint32_t size, Channels layout,
                     DeviceCoverage* coverage, float factor, float scaled_threshold2) {
    __shared__ unsigned bins[256];
    bins[threadIdx.x] = 0;
    __syncthreads();
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < size) {
        size_t i = first + j;
        Cell c = unflatten(g, i);
        // On subsequent frames use only the static bits of the old state.
        // Recompute activity and coverage from the current velocities.
        uint8_t label;
        float guard;
        if (tags) {
            label = tags[i];
            guard = guard_value<Dim>(g, c, i, tags);
        } else {
            uint16_t old = states[i];
            label = uint8_t(old);
            guard = float((old & guard_bit) != 0);
        }
        float x = buffer[layout.data[0].offset(j, c)] * metrics[c.x];
        float y = buffer[layout.data[1].offset(j, c)] * metrics[g.nx + c.y];
        float z = Dim == 3 ? buffer[layout.data[2].offset(j, c)] * metrics[g.nx + g.ny + c.z] : 0.f;
        uint16_t state;
        auto v = prepare_node(x, y, z, guard, label, threshold2, state);
        // Use the same scale for every component and the speed threshold.
        // Report complete loss of any active vector before starting a solve.
        if (factor) {
            auto vec = encode_half(v, factor);
            if (state == 0) {
                float b2 = norm2(decode_half(vec));
                if (b2 == 0.f) atomicExch(&coverage->lost, 1u);
                if (!valid_norm(b2, scaled_threshold2)) state = stationary;
            }
            store_node<Dim>(surf, linear, c, i, vec);
        } else {
            store_node<Dim>(surf, linear, c, i, make_float4(v.x, v.y, v.z, v.guard));
        }
        if (state != stationary) atomicMax(&bins[label], lattice_limit(g, c));
        states[i] = state | (guard > 0.f ? guard_bit : 0);
    }
    __syncthreads();
    unsigned best = bins[threadIdx.x];
    if (best) atomicMax(&coverage->lattice.bins[threadIdx.x], best);
}

// A warp starts in a compact volume so that neighboring rays tend to
// share texture accesses and have similar lengths. A 3D warp covers
// 2 x 4 x 4 seeds and a 2D warp covers 8 x 4. Eight warps form a block.
template <int Dim, Sampling Method> struct Layout {
    static constexpr int sx = Dim == 3 ? 2 : 8;
    static constexpr int sy = 4;
    static constexpr int sz = Dim == 3 ? 4 : 1;
    static constexpr int wx = Dim == 3 ? 2 : 4;
    static constexpr int wy = 2;
    static constexpr int wz = Dim == 3 ? 2 : 1;
    static_assert(sx * sy * sz == 32 && wx * wy * wz == 8);

    static dim3 blocks(Grid g) {
        // A long thin grid can also exceed the 65535 block limit in y
        // or z. Use linear thread indices for this storage layout.
        if constexpr (Method == Sampling::linear_memory) {
            size_t count = (g.size() + 255) / 256;
            if (count > 0x7fffffffu) throw std::length_error("too many CUDA blocks");
            return dim3(unsigned(count));
        }
        return {(unsigned(g.nx) + sx * wx - 1) / (sx * wx),
                (unsigned(g.ny) + sy * wy - 1) / (sy * wy),
                (unsigned(g.nz) + sz * wz - 1) / (sz * wz)};
    }

    __device__ static bool locate(Grid shape, Cell& c) {
        if constexpr (Method == Sampling::linear_memory) {
            size_t id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (id >= size_t(shape.nx) * shape.ny * shape.nz) return false;
            c = unflatten(shape, id);
            return true;
        }
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        c.x = (blockIdx.x * wx + warp % wx) * sx + lane % sx;
        c.y = (blockIdx.y * wy + (warp / wx) % wy) * sy + (lane / sx) % sy;
        c.z = (blockIdx.z * wz + warp / (wx * wy)) * sz + lane / (sx * sy);
        return c.x < shape.nx && c.y < shape.ny && c.z < shape.nz;
    }
};

template <int Dim, Sampling Method>
__global__ void populate(Sampler<Dim, Method> field, Memo memo, const uint16_t* out,
                         const uint8_t* mask) {
    Cell t;
    if (Layout<Dim, Method>::locate(memo.shape, t)) fill_memo<Dim>(field, memo, t, out, mask);
}

template <int Axis> __global__ void agreement_pass(Grid g, const uint16_t* in, uint16_t* out) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(g.nx) * g.ny * g.nz) out[i] = agreement_line<Axis>(g, unflatten(g, i), i, in);
}

template <bool Local, int Dim, Sampling Method, class Cache>
__device__ __forceinline__ uint16_t complete(Sampler<Dim, Method> field, Options opt, Cell seed,
                                             Prediction pred, Cache probes,
                                             unsigned long long* total) {
    uint16_t answer = pred.value;
    if (pred.missing) {
        unsigned active = __activemask();
        unsigned both = __ballot_sync(active, pred.missing == 0xffff);
        if ((threadIdx.x & 31) == unsigned(__ffs(active) - 1))
            atomicAdd(total, static_cast<unsigned long long>(__popc(active) + __popc(both)));
#pragma unroll 1
        for (int back = 0; back < 2; ++back) {
            if (pred.missing & (back ? backward_bits : forward_bits)) {
                uint8_t end =
                    trace<Dim, Local>(field, seed, back ? -opt.step : opt.step, opt, probes);
                answer |= uint16_t(end) << (8 * back);
            }
        }
    }
    return answer;
}

template <bool Points = false, int Dim, Sampling Method>
__global__ void refine(Sampler<Dim, Method> field, Options opt, const uint8_t* mask,
                       const uint16_t* guide, unsigned long long* total, uint16_t* out,
                       const size_t* indices = nullptr, size_t count = 0) {
    Cell c;
    size_t id, slot;
    if constexpr (Points) {
        slot = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (slot >= count) return;
        id = indices[slot];
        c = unflatten(field.grid, id);
    } else {
        if (!Layout<Dim, Method>::locate(field.grid, c)) return;
        id = index(field.grid, c);
        slot = id;
    }
    auto pred = select_fine(id, field.states, mask, guide);
    out[slot] = complete<true>(field, opt, c, pred, Guide{opt.reuse ? guide : nullptr}, total);
}

// Each thread owns one new seed. Combine prediction and integration to
// preserve spatial locality, writing the packed label just once. Only the
// work statistic uses atomics, once per participating warp group.
template <bool Direct, bool Points = false, bool Local = false, int Dim, Sampling Method>
__device__ __forceinline__ void solve_seed(Sampler<Dim, Method> field, Options opt, Level level,
                                           Memo memo, const uint8_t* mask,
                                           unsigned long long* total, uint16_t* output,
                                           const size_t* indices = nullptr, size_t count = 0) {
    Cell ordinal;
    size_t slot = 0;
    if constexpr (Points) {
        static_assert(Direct);
        slot = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (slot >= count) return;
        ordinal = unflatten(field.grid, indices[slot]);
    } else if (!Layout<Dim, Method>::locate(level.shape, ordinal))
        return;
    // Allow the compiler to eliminate the hierarchy from independent paths.
    if constexpr (Direct) {
        level.first = true;
        level.step = 1;
    }
    Cell seed;
    size_t id;
    Prediction pred;
    if (!classify(field.grid, level, memo, ordinal, field.states, mask, output, seed, id, pred))
        return;

    Memo probes = !Direct && opt.reuse ? memo : Memo{};
    output[Points ? slot : id] = complete<Local>(field, opt, seed, pred, probes, total);
}

// Filtered texture reads benefit from more resident warps. With explicit
// interpolation the eight neighbor fetches need more live registers.
// Let the compiler allocate them freely to avoid spills inside the ray loop.
template <class... Args> __global__ void __launch_bounds__(256, 4) solve_filtered(Args... args) {
    solve_seed<false>(args...);
}

template <bool Direct, bool Points = false, bool Local = false, class... Args>
__global__ void solve_explicit(Args... args) {
    solve_seed<Direct, Points, Local>(args...);
}

template <class Field>
__global__ void prepare_columns(Columns table, Field field, size_t n, unsigned long long* invalid) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && !build_column(table, field, i)) atomicExch(invalid, 1ULL);
}

__global__ void trace_columns(Columns table, size_t n, Options opt, unsigned long long* total) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n && solve_column(table, i, opt)) atomicAdd(total, 2ULL);
}

template <int Dim> class CudaEngine final : public Engine {
    Grid g;
    float threshold2;
    bool half_storage;
    mutable Allocation a;
    mutable std::mutex lock;

    void allocate_field() {
        cudaDeviceProp caps{};
        SR_CUDA(cudaGetDeviceProperties(&caps, a.device));
        const int* tex_limit = Dim == 2 ? caps.maxTexture2D : caps.maxTexture3D;
        const int* surf_limit = Dim == 2 ? caps.maxSurface2D : caps.maxSurface3D;
        const int extent[] = {g.nx, g.ny, g.nz};
        for (int d = 0; d < Dim; ++d) {
            if (extent[d] > std::min(tex_limit[d], surf_limit[d])) {
                SR_CUDA(cudaMalloc(&a.linear,
                                   g.size() * (half_storage ? sizeof(ushort4) : sizeof(float4))));
                return;
            }
        }
        auto desc = half_storage ? cudaCreateChannelDescHalf4() : cudaCreateChannelDesc<float4>();
        if constexpr (Dim == 2)
            SR_CUDA(cudaMallocArray(&a.array, &desc, g.nx, g.ny, cudaArraySurfaceLoadStore));
        else
            SR_CUDA(cudaMalloc3DArray(&a.array, &desc, make_cudaExtent(g.nx, g.ny, g.nz),
                                      cudaArraySurfaceLoadStore));
        cudaResourceDesc res{};
        res.resType = cudaResourceTypeArray;
        res.res.array.array = a.array;
        SR_CUDA(cudaCreateSurfaceObject(&a.surface, &res));
        cudaTextureDesc tex{};
        tex.addressMode[0] = tex.addressMode[1] = tex.addressMode[2] = cudaAddressModeClamp;
        tex.filterMode = cudaFilterModeLinear;
        tex.readMode = cudaReadModeElementType;
        SR_CUDA(cudaCreateTextureObject(&a.texture, &res, &tex, nullptr));
        tex.filterMode = cudaFilterModePoint;
        SR_CUDA(cudaCreateTextureObject(&a.point_texture, &res, &tex, nullptr));
    }

    void upload_tiles(const Input& in, int threads, size_t tile, float* buffer) {
        float factor = half_storage ? half_storage_scale(in, threads) : 0.f;
        float scaled_threshold = factor * in.min_speed;
        float scaled_threshold2 = scaled_threshold * scaled_threshold;
        const size_t n = g.size();
        Channels layout{};
        size_t count[Dim]{};
        bool needs_gather = false;
        for (int d = 0; d < Dim; ++d) {
            if (in.interleaved) {
                // A NumPy stack lists the fastest grid axis last.
                layout.data[d] = {Dim - 1 - d, Dim, {}};
            } else {
                count[d] = contiguous_size<Dim>(in, d);
                if (!count[d]) needs_gather = true;
                if (count[d] == n)
                    layout.data[d] = {int(tile) * d, 1, {}};
                else if (count[d]) {
                    auto stride = in.strides[d];
                    layout.data[d] = {
                        int(tile) * d, 0, {int(stride[0]), int(stride[1]), int(stride[2])}};
                }
            }
        }
        std::unique_ptr<float[]> gathered;
        if (needs_gather) gathered.reset(new float[Dim * tile]);
        for (size_t first = 0; first < n; first += tile) {
            size_t len = std::min(tile, n - first);
            if (needs_gather) {
                for (int d = 0; d < Dim; ++d) layout.data[d] = {int(len) * d, 1, {}};
                gather_components(in, first, len, gathered.get(), threads);
                SR_CUDA(cudaMemcpyAsync(buffer, gathered.get(), Dim * len * sizeof(float),
                                        cudaMemcpyHostToDevice, a.stream));
                // The next host gather can overlap pack, but must not
                // overwrite memory that is still in a host-to-device copy.
                SR_CUDA(cudaStreamSynchronize(a.stream));
            } else if (in.interleaved) {
                SR_CUDA(cudaMemcpyAsync(buffer, in.velocity[Dim - 1] + Dim * first,
                                        Dim * len * sizeof(float), cudaMemcpyHostToDevice,
                                        a.stream));
            } else {
                for (int d = 0; d < Dim; ++d) {
                    if (count[d] != n && first) continue;
                    size_t elements = count[d] == n ? len : count[d];
                    SR_CUDA(cudaMemcpyAsync(buffer + tile * d, in.velocity[d] + first,
                                            elements * sizeof(float), cudaMemcpyHostToDevice,
                                            a.stream));
                }
            }
            pack<Dim><<<(len + 255) / 256, 256, 0, a.stream>>>(
                g, a.surface, a.linear, a.states, threshold2, a.staging, buffer, a.tags, first, len,
                layout, a.coverage, factor, scaled_threshold2);
            SR_CUDA(cudaGetLastError());
        }
        if (half_storage) threshold2 = scaled_threshold2;
    }

    template <Sampling Method> Sampler<Dim, Method> sampler() const {
        return {g,          a.states,
                threshold2, Method == Sampling::point ? a.point_texture : a.texture,
                a.linear,   half_storage};
    }

    template <bool Direct, Sampling Method, bool Local = false>
    void launch(Options opt, const uint8_t* mask) const {
        const auto field = sampler<Method>();
        for (int s = opt.stride; s; s /= 2) {
            Level level(g, s, opt.stride, opt.wide);
            Memo memo{};
            if constexpr (!Direct) {
                if (!level.first) {
                    memo = make_memo(g, s * 2, level.wide, a.stable);
                    populate<<<Layout<Dim, Method>::blocks(memo.shape), 256, 0, a.stream>>>(
                        field, memo, a.output, mask);
                    SR_CUDA(cudaGetLastError());
                }
            }
            dim3 blocks = Layout<Dim, Method>::blocks(level.shape);
            if constexpr (Method == Sampling::filtered) {
                static_assert(!Direct);
                solve_filtered<<<blocks, 256, 0, a.stream>>>(field, opt, level, memo, mask, a.total,
                                                             a.output);
            } else {
                solve_explicit<Direct, false, Local><<<blocks, 256, 0, a.stream>>>(
                    field, opt, level, memo, mask, a.total, a.output);
            }
            SR_CUDA(cudaGetLastError());
        }
    }

public:
    CudaEngine(const Input& in, int device, int threads, bool reduced)
        : g(in.grid), threshold2(in.min_speed * in.min_speed), half_storage(reduced), a(device) {
        DeviceScope use(device);
        const size_t n = g.size();
        SR_CUDA(cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking));
        allocate_field();
        SR_CUDA(cudaMalloc(&a.states, n * sizeof(uint16_t)));
        SR_CUDA(cudaMalloc(&a.tags, n));
        SR_CUDA(cudaMemcpyAsync(a.tags, in.regions, n, cudaMemcpyHostToDevice, a.stream));

        // Bound staging space even when the input field is several GiB.
        size_t tile = std::min<size_t>(upload_nodes, n);
        size_t axes = g.nx + g.ny + g.nz;
        SR_CUDA(cudaMalloc(&a.staging, (axes + Dim * tile) * sizeof(float)));
        const int lengths[] = {g.nx, g.ny, g.nz};
        int offset = 0;
        for (int d = 0; d < Dim; ++d) {
            SR_CUDA(cudaMemcpyAsync(a.staging + offset, in.metric[d], lengths[d] * sizeof(float),
                                    cudaMemcpyHostToDevice, a.stream));
            offset += lengths[d];
        }
        SR_CUDA(cudaMalloc(&a.coverage, sizeof(DeviceCoverage)));
        pack_field(in, threads);
        if (!in.reusable) {
            SR_CUDA(cudaFree(a.coverage));
            a.coverage = nullptr;
            SR_CUDA(cudaFree(a.staging));
            a.staging = nullptr;
        }
        SR_CUDA(cudaFree(a.tags));
        a.tags = nullptr;
        SR_CUDA(cudaMalloc(&a.total, sizeof(*a.total)));
    }

    void update(const Input& in, int threads) override {
        if (!a.staging) throw std::logic_error("cannot update a fixed tracer");
        DeviceScope use(a.device);
        pack_field(in, threads);
    }

    void pack_field(const Input& in, int threads) {
        // The half-precision scale, active seeds and lattice coverage can
        // all change, even with the same region map on every frame.
        threshold2 = in.min_speed * in.min_speed;
        size_t tile = std::min<size_t>(upload_nodes, g.size());
        size_t axes = g.nx + g.ny + g.nz;
        SR_CUDA(cudaMemsetAsync(a.coverage, 0, sizeof(DeviceCoverage), a.stream));
        upload_tiles(in, threads, tile, a.staging + axes);
        DeviceCoverage coverage;
        SR_CUDA(cudaMemcpyAsync(&coverage, a.coverage, sizeof(DeviceCoverage),
                                cudaMemcpyDeviceToHost, a.stream));
        SR_CUDA(cudaStreamSynchronize(a.stream));
        if (coverage.lost)
            throw std::invalid_argument(
                "float16 would erase an active vector. Use storage='float32'.");
        max_stride = coverage.lattice.limit(g);
        has_terminals = coverage.lattice.has_terminals();
    }

    uint64_t solve_points(const Options& opt, const size_t* indices, size_t count,
                          uint16_t* out) const override {
        DeviceScope use(a.device);
        std::lock_guard<std::mutex> guard(lock);
        if (!count) return 0;
        if (count > size_t(0x7fffffffu) * 256) throw std::length_error("too many CUDA blocks");
        // Keep sparse work independent of the full output, mask and parent
        // cache. A points-only tracer never allocates those three arrays.
        size_t* ids;
        SR_CUDA(cudaMalloc(&ids, count * (sizeof(size_t) + sizeof(uint16_t))));
        std::unique_ptr<size_t, decltype(&cudaFree)> buffer(ids, &cudaFree);
        auto* answer = reinterpret_cast<uint16_t*>(ids + count);
        SR_CUDA(cudaMemcpyAsync(ids, indices, count * sizeof(size_t), cudaMemcpyHostToDevice,
                                a.stream));
        SR_CUDA(cudaMemsetAsync(a.total, 0, sizeof(*a.total), a.stream));
        unsigned blocks = unsigned((count + 255) / 256);
        auto run = [&](auto field) {
            if (opt.refined)
                refine<true><<<blocks, 256, 0, a.stream>>>(field, opt, nullptr, nullptr, a.total,
                                                           answer, ids, count);
            else if (a.linear || local_coordinates(g, opt.step))
                solve_explicit<true, true, true><<<blocks, 256, 0, a.stream>>>(
                    field, opt, Level(g, 1, 1), Memo{}, nullptr, a.total, answer, ids, count);
            else
                solve_explicit<true, true><<<blocks, 256, 0, a.stream>>>(
                    field, opt, Level(g, 1, 1), Memo{}, nullptr, a.total, answer, ids, count);
        };
        if (a.linear)
            run(sampler<Sampling::linear_memory>());
        else
            run(sampler<Sampling::point>());
        SR_CUDA(cudaGetLastError());
        return download(answer, out, count);
    }

    void release_workspace() const override {
        DeviceScope use(a.device);
        std::lock_guard<std::mutex> guard(lock);
        auto release = [](auto*& p) {
            if (p) {
                SR_CUDA(cudaFree(p));
                p = nullptr;
            }
        };
        release(a.stable);
        a.stable_bytes = 0;
        release(a.mask);
        release(a.output);
    }

    const uint8_t* prepare_output(const uint8_t* mask, bool hierarchical,
                                  bool refined = false) const {
        // Allocate every required buffer before starting the mask transfer
        // or the first level. A memory error can then be handled immediately.
        if (!a.output) SR_CUDA(cudaMalloc(&a.output, g.size() * sizeof(uint16_t)));
        if (mask && !a.mask) SR_CUDA(cudaMalloc(&a.mask, g.size()));
        if (hierarchical) {
            // The dense guide replaces the parent table after the last
            // level. Allocate for the larger of the two uses.
            size_t bytes = Level(g, 2, 2).shape.size() * sizeof(uint32_t);
            if (refined) bytes = std::max(bytes, g.size() * sizeof(uint16_t));
            if (bytes > a.stable_bytes) {
                if (a.stable) SR_CUDA(cudaFree(a.stable));
                a.stable = nullptr;
                a.stable_bytes = 0;
                SR_CUDA(cudaMalloc(&a.stable, bytes));
                a.stable_bytes = bytes;
            }
        }
        if (mask)
            SR_CUDA(cudaMemcpyAsync(a.mask, mask, g.size(), cudaMemcpyHostToDevice, a.stream));
        SR_CUDA(cudaMemsetAsync(a.total, 0, sizeof(*a.total), a.stream));
        return mask ? a.mask : nullptr;
    }

    uint64_t solve_columns(const Options& opt, int axis, const uint8_t* mask,
                           uint16_t* out) const override {
        DeviceScope use(a.device);
        std::lock_guard<std::mutex> guard(lock);
        ColumnGrid shape(g, axis);
        size_t n = shape.count();
        if (n > size_t(0x7fffffffu) * 256) throw std::length_error("too many CUDA blocks");
        unsigned blocks = unsigned((n + 255) / 256);
        Column* columns;
        SR_CUDA(cudaMalloc(&columns, n * sizeof(Column)));
        std::unique_ptr<Column, decltype(&cudaFree)> buffer(columns, &cudaFree);
        const auto selection = prepare_output(mask, false);
        Columns table{shape, columns, a.states, selection, a.output, threshold2};
        if (a.linear)
            prepare_columns<<<blocks, 256, 0, a.stream>>>(table, sampler<Sampling::linear_memory>(),
                                                          n, a.total);
        else
            prepare_columns<<<blocks, 256, 0, a.stream>>>(table, sampler<Sampling::point>(), n,
                                                          a.total);
        SR_CUDA(cudaGetLastError());
        unsigned long long invalid = 0;
        SR_CUDA(
            cudaMemcpyAsync(&invalid, a.total, sizeof(invalid), cudaMemcpyDeviceToHost, a.stream));
        SR_CUDA(cudaStreamSynchronize(a.stream));
        if (invalid) throw std::invalid_argument("index velocity varies along the requested axis");
        if (opt.outside || has_terminals) {
            trace_columns<<<blocks, 256, 0, a.stream>>>(table, n, opt, a.total);
            SR_CUDA(cudaGetLastError());
        }
        return download(a.output, out, g.size());
    }

    template <Sampling Method> void refine_selected(Options fine, const uint8_t* mask) const {
        size_t blocks = (g.size() + 255) / 256;
        if (blocks > 0x7fffffffu) throw std::length_error("too many CUDA blocks");
        auto* guide = fine.stride > 1 ? reinterpret_cast<uint16_t*>(a.stable) : nullptr;
        if (guide) {
            agreement_pass<0><<<unsigned(blocks), 256, 0, a.stream>>>(g, a.output, guide);
            SR_CUDA(cudaGetLastError());
            agreement_pass<1><<<unsigned(blocks), 256, 0, a.stream>>>(g, guide, a.output);
            SR_CUDA(cudaGetLastError());
            agreement_pass<2><<<unsigned(blocks), 256, 0, a.stream>>>(g, a.output, guide);
            SR_CUDA(cudaGetLastError());
        }
        refine<false><<<Layout<Dim, Method>::blocks(g), 256, 0, a.stream>>>(
            sampler<Method>(), fine, mask, guide, a.total, a.output);
        SR_CUDA(cudaGetLastError());
    }

    uint64_t solve(const Options& request, const uint8_t* mask, uint16_t* out) const override {
        DeviceScope use(a.device);
        std::lock_guard<std::mutex> guard(lock);
        bool extra = request.refined && request.stride > 1;
        const auto opt = extra ? survey(request) : request;
        const auto selection = prepare_output(mask, opt.stride > 1, extra);
        // Hardware filtering is faster, but quantization of the fractional
        // coordinates can dominate the path error as the step gets smaller.
        if (!request.refined || extra) {
            if (a.linear) {
                if (opt.stride == 1)
                    launch<true, Sampling::linear_memory, true>(opt, selection);
                else
                    launch<false, Sampling::linear_memory, true>(opt, selection);
            } else if (local_coordinates(g, opt.step)) {
                if (opt.stride == 1)
                    launch<true, Sampling::point, true>(opt, selection);
                else
                    launch<false, Sampling::point, true>(opt, selection);
            } else if (opt.stride == 1)
                launch<true, Sampling::point>(opt, selection);
            else if (opt.step <= .25f)
                launch<false, Sampling::point>(opt, selection);
            else
                launch<false, Sampling::filtered>(opt, selection);
        }
        if (request.refined) {
            if (a.linear)
                refine_selected<Sampling::linear_memory>(request, selection);
            else
                refine_selected<Sampling::point>(request, selection);
        }
        return download(a.output, out, g.size());
    }

private:
    uint64_t download(const uint16_t* answer, uint16_t* out, size_t count) const {
        unsigned long long total = 0;
        SR_CUDA(cudaMemcpyAsync(out, answer, count * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                                a.stream));
        SR_CUDA(cudaMemcpyAsync(&total, a.total, sizeof(total), cudaMemcpyDeviceToHost, a.stream));
        SR_CUDA(cudaStreamSynchronize(a.stream));
        return total;
    }
};

} // namespace

std::unique_ptr<Engine> make_cuda(const Input& in, int device, int threads, bool reduced) {
    if (in.grid.nz == 1) return std::make_unique<CudaEngine<2>>(in, device, threads, reduced);
    return std::make_unique<CudaEngine<3>>(in, device, threads, reduced);
}

int cuda_devices() {
    int n = 0;
    auto status = cudaGetDeviceCount(&n);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        cudaGetLastError();
        return 0;
    }
    SR_CUDA(status);
    return n;
}

} // namespace streamreach
