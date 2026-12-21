#pragma once

#include "integrator.hpp"
#include <climits>
#include <cstring>
#include <type_traits>

#ifdef STREAMREACH_XSIMD
#include <xsimd/xsimd.hpp>
#ifndef XSIMD_NO_SUPPORTED_ARCHITECTURE
#define SR_VECTORIZE
#endif
#endif

#ifdef SR_VECTORIZE
namespace streamreach {
namespace {
// Each register contains the three vector components and a guard value.
// Four-lane batches map to 128-bit SIMD on both x86 and ARM. Copy through a
// float array so we never index across the members of a C++ struct.
using Pack = xsimd::make_sized_batch_t<float, 4>;

template <class T> inline Pack load(const T& p) {
    alignas(16) float data[4];
    static_assert(sizeof(T) == sizeof(data));
    std::memcpy(data, &p, sizeof(data));
    return Pack::load_aligned(data);
}

template <class T> inline T unpack(Pack v) {
    alignas(16) float data[4];
    static_assert(sizeof(T) == sizeof(data));
    v.store_aligned(data);
    T result;
    std::memcpy(&result, data, sizeof(data));
    return result;
}

inline Pack blend(Pack a, Pack b, float t) {
    return a + Pack(t) * (b - a);
}

// Keep the frequently updated parts of a group of rays together. One batch
// holds up to sixteen independent rays. Ordinary interpolation also uses a
// four-lane layout with all components of a node in the same register.
template <int Dim, int Count, bool Fine, bool Local> struct RayBlock {
    using Eight = xsimd::make_sized_batch_t<float, 8>;
    using Sixteen = xsimd::make_sized_batch_t<float, 16>;
    using Short = std::conditional_t<std::is_void_v<Eight>, Pack, Eight>;
    using Batch = std::conditional_t<std::is_void_v<Sixteen>, Short, Sixteen>;
    using Ints = decltype(xsimd::to_int(Batch{}));
    static constexpr int width = int(Batch::size);
    static_assert(Count % width == 0 && width % 4 == 0);

    struct alignas(64) Channel {
        float data[Count];
        Batch get(int i) const { return Batch::load_aligned(data + i); }
        void put(int i, Batch value) { value.store_aligned(data + i); }
    };

    struct Coordinates {
        Channel x, y, z;
        Position get(int i) const { return {x.data[i], y.data[i], z.data[i], 0.f}; }
        void put(int i, Position v) {
            x.data[i] = v.x;
            y.data[i] = v.y;
            z.data[i] = v.z;
        }
    };

    Coordinates p, mid, prev, correction;
    struct Empty {};
    std::conditional_t<Fine, Coordinates, Empty> change;
    Channel step;
    Channel vx, vy, vz, guard;

    State state(int i) const { return {p.get(i), mid.get(i), prev.get(i), correction.get(i)}; }

    void put(int i, const State& s, float h, Position delta = {}) {
        if constexpr (Fine) change.put(i, delta);
        p.put(i, s.p);
        mid.put(i, s.mid);
        prev.put(i, s.prev);
        correction.put(i, s.correction);
        step.data[i] = h;
    }

    void move(int to, int from) {
        if constexpr (Fine)
            put(to, state(from), step.data[from], change.get(from));
        else
            put(to, state(from), step.data[from]);
    }

    // Short steps revisit a cell for many consecutive samples. A lane
    // caches the corner values by cell offset. Even a newly refilled
    // lane can reuse an entry with the same offset. The cache lasts
    // only for this packet and this field.
    struct Corners {
        static constexpr int size = 1 << Dim;
        using Component = Channel[size];
        Component x, y;
        std::conditional_t<Dim == 3, Component, Empty> z;
        alignas(64) std::int32_t previous[Count];

        Corners() {
            // Active only on padded volumes of at most INT_MAX nodes.
            // No offset relative to an interior node can equal INT_MIN.
            for (auto& id : previous) id = INT_MIN;
        }

        // Interpolate in y, then z, then x. Here each lane represents
        // a distinct sample throughout, including the corner loads.
        static Batch interpolate(const Component& values, int i, Batch dx, Batch dy, Batch dz) {
            auto row = [&](int k) {
                auto lo = values[k].get(i);
                return lo + dy * (values[k + 2].get(i) - lo);
            };
            auto a = row(0), b = row(1);
            if constexpr (Dim == 3) {
                a += dz * (row(4) - a);
                b += dz * (row(5) - b);
            }
            return a + dx * (b - a);
        }

        template <class Field>
        void sample(RayBlock& rays, const Field& field, const std::int32_t* offsets,
                    const Coordinates& delta, int count) {
            static_assert(Count <= 64);
            uint64_t changed = 0;
            for (int i = 0; i < count; i += width) {
                Ints id = Ints::load_aligned(offsets + i);
                auto different = id != Ints::load_aligned(previous + i);
                changed |= uint64_t(different.mask()) << i;
                id.store_aligned(previous + i);
            }
            while (changed) {
#if defined(__GNUC__) || defined(__clang__)
                int i = __builtin_ctzll(changed);
#else
                int i = 0;
                while (!((changed >> i) & 1)) ++i;
#endif
                changed &= changed - 1;
                const auto* base = field.nodes + previous[i];
                float marked = 0;
                for (int j = 0; j < size; ++j) {
                    const auto& v =
                        base[(j & 1) + ((j >> 1) & 1) * field.line + (j >> 2) * field.plane_size];
                    x[j].data[i] = v.x;
                    y[j].data[i] = v.y;
                    if constexpr (Dim == 3) z[j].data[i] = v.z;
                    marked += v.guard;
                }
                // A positive guard at any corner is sufficient to request
                // an exact chord check, even if its weight would be zero.
                rays.guard.data[i] = marked;
            }
            for (int i = 0; i < count; i += width) {
                Batch dx = delta.x.get(i), dy = delta.y.get(i);
                Batch dz = Dim == 3 ? delta.z.get(i) : Batch(0.f);
                rays.vx.put(i, interpolate(x, i, dx, dy, dz));
                rays.vy.put(i, interpolate(y, i, dx, dy, dz));
                if constexpr (Dim == 3) rays.vz.put(i, interpolate(z, i, dx, dy, dz));
            }
        }
    };

    Corners corners;

    template <class Field> void gather(const Field& field, int count, float h) {
        // Use full pointer offsets for volumes that cannot be addressed
        // with signed 32-bit lane indices. That path uses prefetching
        // and the same SIMD integrator at all step sizes.
        const ptrdiff_t padded = field.plane_size * (Dim == 3 ? field.grid.nz + 4 : 1);
        if (padded > INT_MAX) {
            using Box = decltype(field.template locate<true>(Position{}));
            Box boxes[Count];
            for (int i = 0; i < count; ++i) {
                if constexpr (Local)
                    boxes[i] = field.template locate_local<true>(p.get(i), mid.get(i));
                else
                    boxes[i] = field.template locate<true>(mid.get(i));
            }
            transpose(count, [&](int k) { return field.interpolate(boxes[k]); });
            return;
        }
        // The origin is inside the padding. A negative offset here
        // addresses the halo without clamping.
        alignas(64) std::int32_t offsets[Count];
        Coordinates delta;
        for (int i = 0; i < count; i += width) {
            auto lower = [i](const Channel& current, const Channel& predict, Channel& fraction) {
                Batch offset = predict.get(i);
                Batch base(0.f);
                if constexpr (Local) {
                    Batch value = current.get(i);
                    base = xsimd::floor(value);
                    offset += (value - base);
                }
                Batch id = xsimd::floor(offset);
                fraction.put(i, offset - id);
                return xsimd::to_int(base + id);
            };
            Ints x = lower(p.x, mid.x, delta.x);
            Ints y = lower(p.y, mid.y, delta.y);
            Ints z = Dim == 3 ? lower(p.z, mid.z, delta.z) : Ints(0);
            Ints id = x + y * Ints(int(field.line)) + z * Ints(int(field.plane_size));
            id.store_aligned(offsets + i);
        }

        if (h <= .0625f) {
            corners.sample(*this, field, offsets, delta, count);
            return;
        }
        if (h > (width >= 8 ? .125f : .0625f)) {
            for (int i = 0; i < count; ++i) field.prefetch(field.nodes + offsets[i]);
        }
        transpose(count, [&](int k) {
            return field.interpolate({field.nodes + offsets[k], delta.x.data[k], delta.y.data[k],
                                      Dim == 3 ? delta.z.data[k] : 0.f});
        });
    }

    template <class Sample> void transpose(int count, Sample sample) {
        for (int i = 0; i < count; i += 4) {
            Pack a[4];
            for (int j = 0; j < 4; ++j) a[j] = load(sample(i + j));
            xsimd::transpose(a, a + 4);
            a[0].store_aligned(vx.data + i);
            a[1].store_aligned(vy.data + i);
            if constexpr (Dim == 3) a[2].store_aligned(vz.data + i);
            a[3].store_aligned(guard.data + i);
        }
    }

    // Vector form of midpoint_weight(). Bound the divisor even on
    // lanes without a crossing, where the smooth coefficient is used.
    Batch weight(int i, Batch x, Batch y, Batch z) const {
        auto gap = [](Batch p, Batch v, Batch dv, Batch error) {
            auto offset = (p - xsimd::nearbyint(p)) - error - Batch(.5f) * v - Batch(.125f) * dv;
            return xsimd::abs(v) - xsimd::abs(offset);
        };
        Batch dx = prev.x.get(i), dy = prev.y.get(i);
        Batch gx = gap(x, dx, change.x.get(i), correction.x.get(i)),
              gy = gap(y, dy, change.y.get(i), correction.y.get(i));
        Batch best = xsimd::max(gx, gy);
        Batch size = xsimd::select(gx > gy, xsimd::abs(dx), xsimd::abs(dy));
        if constexpr (Dim == 3) {
            Batch dz = prev.z.get(i);
            Batch gz = gap(z, dz, change.z.get(i), correction.z.get(i));
            size = xsimd::select(gz > best, xsimd::abs(dz), size);
            best = xsimd::max(best, gz);
        }
        Batch t = xsimd::max(best, Batch(0.f)) / xsimd::max(size, Batch(FLT_MIN)) - Batch(.5f);
        return xsimd::select(best > Batch(FLT_MIN), Batch(.5f) * t * t, Batch(1.f / 24));
    }

    // Same midpoint prediction and compensated sum as push(). Restart
    // only failing lanes at their previous position. All other lanes keep
    // their update, including those adjacent to a stagnation point.
    template <bool Small, class Check> void advance(int i, float threshold2, Check check) {
        Batch x = vx.get(i), y = vy.get(i), z = Dim == 3 ? vz.get(i) : Batch(0.f);
        Batch b2 = x * x + y * y + z * z;
        auto failed = ~((b2 > Batch(threshold2)) & (b2 >= Batch(FLT_MIN)) & (b2 <= Batch(FLT_MAX)));
        if (xsimd::any(failed)) b2 = xsimd::select(failed, Batch(1.f), b2);
        Batch scale = step.get(i) / xsimd::sqrt(b2);
        Batch dx = x * scale, dy = y * scale, dz = z * scale;
        Batch px = p.x.get(i), py = p.y.get(i), pz = Dim == 3 ? p.z.get(i) : Batch(0.f);
        Batch ex(0.f), ey(0.f), ez(0.f);
        if constexpr (Local) {
            ex = correction.x.get(i);
            ey = correction.y.get(i);
            if constexpr (Dim == 3) ez = correction.z.get(i);
        }
        Batch ax, ay, az(0.f), sx, sy, sz;
        if constexpr (Fine) {
            Batch w = weight(i, px, py, pz);
            auto update = [i, w](Channel& previous, Channel& diff, Channel& error, Batch d,
                                 Batch& shift) {
                Batch delta = d - previous.get(i);
                Batch second = delta - diff.get(i);
                diff.put(i, delta);
                shift = Batch(.875f) * d - Batch(.375f) * previous.get(i) + Batch(1.f / 3) * second;
                return d - (error.get(i) - w * second);
            };
            ax = update(prev.x, change.x, correction.x, dx, sx);
            ay = update(prev.y, change.y, correction.y, dy, sy);
            if constexpr (Dim == 3) az = update(prev.z, change.z, correction.z, dz, sz);
        } else {
            ax = dx - correction.x.get(i);
            ay = dy - correction.y.get(i);
            if constexpr (Dim == 3) az = dz - correction.z.get(i);
            sx = Batch(.875f) * dx - Batch(.375f) * prev.x.get(i);
            sy = Batch(.875f) * dy - Batch(.375f) * prev.y.get(i);
            if constexpr (Dim == 3) sz = Batch(.875f) * dz - Batch(.375f) * prev.z.get(i);
        }
        Batch qx = px + ax, qy = py + ay, qz = pz + az;
        if constexpr (!Small) {
            Batch distance(guard_distance);
            failed = failed | (xsimd::abs((Local ? ax : qx) - mid.x.get(i)) > distance) |
                     (xsimd::abs((Local ? ay : qy) - mid.y.get(i)) > distance);
            if constexpr (Dim == 3)
                failed = failed | (xsimd::abs((Local ? az : qz) - mid.z.get(i)) > distance);
        }
        auto store = [i](Channel& position, Channel& predict, Channel& previous, Channel& error,
                         Batch start, Batch adjustment, Batch end, Batch increment, Batch shift) {
            Batch next_error = (end - start) - adjustment;
            if constexpr (Local)
                predict.put(i, shift - next_error);
            else
                predict.put(i, end + shift);
            previous.put(i, increment);
            position.put(i, end);
            error.put(i, next_error);
        };
        store(p.x, mid.x, prev.x, correction.x, px, ax, qx, dx, sx);
        store(p.y, mid.y, prev.y, correction.y, py, ay, qy, dy, sy);
        if constexpr (Dim == 3) store(p.z, mid.z, prev.z, correction.z, pz, az, qz, dz, sz);
        auto guarded = guard.get(i) > Batch(0.f);
        unsigned bits = unsigned((failed | guarded).mask());
        if (bits) {
            if constexpr (Local)
                check(px, py, pz, bits, unsigned(failed.mask()), ex, ey, ez);
            else
                check(px, py, pz, bits, unsigned(failed.mask()));
        }
    }
};

} // namespace
} // namespace streamreach
#endif
