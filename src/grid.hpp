#pragma once

#include "streamreach/engine.hpp"
#include <cfloat>
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define SR_INLINE __host__ __device__ __forceinline__
#else
#define SR_INLINE inline
#endif

namespace streamreach {

struct Cell {
    int x, y, z;
};

struct alignas(16) Node {
    float x, y, z;
    // A positive interpolant means the next chord might hit a label or a face.
    float guard;
};

struct alignas(16) Position {
    float x, y, z;
    float pad;
};

// The low byte is always the terminal ID. A CUDA series also keeps the
// fixed guard bit here after releasing its separate copy of the labels.
constexpr uint16_t stationary = 256;
constexpr uint16_t guard_bit = 512;

SR_INLINE uint16_t seed_state(uint16_t stored) {
    return stored & (guard_bit - 1);
}

constexpr uint16_t forward_bits = 0x00ff;
constexpr uint16_t backward_bits = 0xff00;

// A point belongs to all power-of-two lattices up to its lowest
// nonzero coordinate bit. Last nodes are present on every lattice.
// Keep at least one representative for each region and for free seeds.
SR_INLINE unsigned lattice_limit(Grid g, Cell p) {
    int v = (p.x == g.nx - 1 ? 0 : p.x) | (p.y == g.ny - 1 ? 0 : p.y) | (p.z == g.nz - 1 ? 0 : p.z);
    return v ? unsigned(v & -v) : 1u << 22;
}

struct Coverage {
    unsigned bins[256];

    bool has_terminals() const {
        for (int i = 1; i < 256; ++i)
            if (bins[i]) return true;
        return false;
    }

    int limit(Grid g) const {
        unsigned s = 1u << 22;
        for (auto v : bins)
            if (v && v < s) s = v;
        // Use at least four intervals on the longest grid axis.
        while (s > 1 && 4 * s >= unsigned(g.nx) && 4 * s >= unsigned(g.ny) &&
               4 * s >= unsigned(g.nz))
            s /= 2;
        return int(s);
    }
};

SR_INLINE int smaller(int a, int b) {
    return a < b ? a : b;
}

SR_INLINE size_t index(Grid g, Cell c) {
    return (size_t(c.z) * g.ny + c.y) * g.nx + c.x;
}

SR_INLINE Cell unflatten(Grid g, size_t i) {
    size_t line = i / g.nx;
    return {int(i % g.nx), int(line % g.ny), int(line / g.ny)};
}

SR_INLINE Position point(Cell c) {
    return {float(c.x), float(c.y), float(c.z), 0.f};
}

SR_INLINE float norm2(Node v) {
    return v.x * v.x + v.y * v.y + v.z * v.z;
}

SR_INLINE bool valid_norm(float b2, float threshold2) {
    return b2 > threshold2 && b2 >= FLT_MIN && b2 <= FLT_MAX;
}

// Dilate terminal labels by one voxel and mark the grid faces. Trilinear
// sampling of this channel lets us bypass exact voxel traversal on most steps.
// The integrator bounds how far the sample may be from either end of the chord.
template <int Dim> SR_INLINE float guard_value(Grid g, Cell c, size_t i, const uint8_t* tags) {
    if (c.x == 0 || c.x == g.nx - 1 || c.y == 0 || c.y == g.ny - 1 ||
        (Dim == 3 && (c.z == 0 || c.z == g.nz - 1)))
        return 1.f;
    const auto* center = tags + i;
    unsigned any = 0;
    constexpr int dz = Dim == 3 ? 1 : 0;
    for (int k = -dz; k <= dz; ++k) {
        for (int j = -1; j <= 1; ++j) {
            const auto* r = center + (ptrdiff_t(k) * g.ny + j) * g.nx;
            any |= unsigned(r[-1] | r[0] | r[1]);
        }
    }
    return float(any != 0);
}

SR_INLINE Node prepare_node(float x, float y, float z, float guard, uint8_t label, float threshold2,
                            uint16_t& state) {
    Node v{x, y, z, guard};
    float b2 = norm2(v);
    if (!(b2 <= FLT_MAX)) v = {0, 0, 0, guard};
    state = label ? uint16_t(label) : valid_norm(b2, threshold2) ? 0 : stationary;
    return v;
}

SR_INLINE int nearest(float p) {
    // Preserve the half-open convention even immediately below a half integer.
    float low = floorf(p);
    return int(low) + int(p - low >= .5f);
}

#ifdef STREAMREACH_WITH_CUDA
// Global power-of-two scale for a half-precision device snapshot.
float half_storage_scale(const Input& in, int threads);

// Copy a logical interval of possibly strided host views into a CUDA upload tile.
void gather_components(const Input& in, size_t first, size_t count, float* dst, int threads);
#endif

} // namespace streamreach
