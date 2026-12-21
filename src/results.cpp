#include "streamreach/engine.hpp"
#include <algorithm>
#include <omp.h>

namespace streamreach {
namespace {

inline bool resolved(uint16_t pair) {
    return (pair >= 256) & ((pair & 255) != 0);
}

inline uint8_t hits(uint16_t pair, uint8_t region) {
    return uint8_t(((pair >> 8) == region) + ((pair & 255) == region));
}

template <bool Count, bool Masked>
inline uint16_t key(const uint16_t* pairs, const uint8_t* mask, size_t i, uint8_t region) {
    uint16_t pair = pairs[i];
    bool valid = resolved(pair);
    if constexpr (Masked) valid &= mask[i] != 0;
    // Use zero exclusively for unknown or ignored samples.
    uint16_t code = Count ? uint16_t(1 + hits(pair, region)) : pair;
    // Keep a full-word mask through the comparisons so that the loop can
    // vectorize even when validity varies between neighboring points.
    return code & uint16_t(-int(valid));
}

inline uint16_t different(uint16_t a, uint16_t b) {
    return (b != 0) & (b != a);
}

// Write only the current sample. Checking each edge from both sides trades
// a few cached loads for a single parallel pass without atomic writes.
template <bool Count, bool Masked>
void boundary(Grid g, const uint16_t* pairs, const uint8_t* mask, uint8_t region, uint8_t* out,
              int workers) {
    const size_t line = g.nx, plane = line * g.ny;
#pragma omp parallel for collapse(2) schedule(static) num_threads(workers) if (workers > 1)
    for (WorkIndex z = 0; z < g.nz; ++z) {
        for (int y = 0; y < g.ny; ++y) {
            const size_t row = z * plane + y * line;
            const size_t ym = y ? row - line : row;
            const size_t yp = y + 1 < g.ny ? row + line : row;
            const size_t zm = z ? row - plane : row;
            const size_t zp = z + 1 < g.nz ? row + plane : row;
            auto read = [=](size_t i) { return key<Count, Masked>(pairs, mask, i, region); };
            auto check = [=](size_t x, size_t left, size_t right) {
                uint16_t a = read(row + x);
                uint16_t edge = different(a, read(row + left)) | different(a, read(row + right)) |
                                different(a, read(ym + x)) | different(a, read(yp + x)) |
                                different(a, read(zm + x)) | different(a, read(zp + x));
                out[row + x] = (a != 0) & edge;
            };
            // Clamp just the end points so the interior loop has regular strides.
            check(0, 0, 1);
#pragma omp simd
            for (int x = 1; x < g.nx - 1; ++x) check(x, x - 1, x + 1);
            check(line - 1, line - 2, line - 1);
        }
    }
}

// Form a small block of class codes with regular SIMD loads before
// updating the counters. Keep independent sums for runs of one class.
template <bool Previous, bool Masked>
void histogram(size_t n, const uint16_t* pairs, const uint16_t* previous, const uint8_t* mask,
               uint8_t region, int64_t* out, int workers) {
    constexpr int bins = Previous ? 16 : 4;
    constexpr size_t block = 2048;
    std::fill_n(out, bins, int64_t(0));
#pragma omp parallel num_threads(workers) if (workers > 1)
    {
        // The last bin absorbs unselected seeds.
        int64_t local[8][bins + 1]{};
        alignas(64) uint16_t codes[block];
#pragma omp for schedule(static) nowait
        for (size_t first = 0; first < n; first += block) {
            size_t end = std::min(first + block, n);
#pragma omp simd
            for (size_t i = first; i < end; ++i) {
                unsigned part = key<true, false>(pairs, nullptr, i, region);
                if constexpr (Previous) part += 4 * key<true, false>(previous, nullptr, i, region);
                if constexpr (Masked) {
                    if (!mask[i]) part = bins;
                }
                codes[i - first] = uint16_t(part);
            }
            for (size_t i = first; i < end; ++i) ++local[i & 7][codes[i - first]];
        }
        for (int cell = 0; cell < bins; ++cell) {
            int64_t sum = 0;
            for (auto& lane : local) sum += lane[cell];
#pragma omp atomic update
            out[cell] += sum;
        }
    }
}

} // namespace

void transpose_bytes(Grid g, const uint8_t* src, uint8_t* dst, int threads) {
    // A direct copy between orders reads an entire plane apart. A small
    // tile keeps adjacent bytes of each input cache line in use together,
    // including on power-of-two grids with highly aligned planes.
    constexpr int block = 16;
    int workers = threads ? threads : omp_get_max_threads();
    workers = int(std::min<size_t>(workers, 1 + g.size() / 131072));
    const size_t from = size_t(g.nx) * g.ny;
    const size_t to = size_t(g.nz) * g.ny;
#pragma omp parallel for collapse(2) schedule(static) num_threads(workers) if (workers > 1)
    for (WorkIndex y = 0; y < g.ny; ++y) {
        for (int i = 0; i < g.nx; i += block) {
            for (int k = 0; k < g.nz; k += block) {
                int height = std::min(block, g.nz - k);
                for (int x = i; x < std::min(i + block, g.nx); ++x) {
                    const uint8_t* a = src + k * from + y * g.nx + x;
                    uint8_t* b = dst + x * to + y * g.nz + k;
                    for (int j = 0; j < height; ++j) b[j] = a[j * from];
                }
            }
        }
    }
}

void extract(Grid g, const uint16_t* pairs, uint8_t region, bool edges, const uint8_t* mask,
             uint8_t* out, int threads) {
    const size_t n = g.size();
    int workers = threads ? threads : omp_get_max_threads();
    workers = int(std::min<size_t>(workers, 1 + n / 65536));
    if (!edges) {
        // Keep the contiguous SIMD loop separate from the team scheduler.
        constexpr size_t chunk = 65536;
#pragma omp parallel for schedule(static) num_threads(workers) if (workers > 1)
        for (size_t begin = 0; begin < n; begin += chunk) {
            size_t end = std::min(n, begin + chunk);
#pragma omp simd
            for (size_t i = begin; i < end; ++i)
                out[i] = region ? hits(pairs[i], region) : uint8_t(resolved(pairs[i]));
        }
    } else if (region) {
        if (mask)
            boundary<true, true>(g, pairs, mask, region, out, workers);
        else
            boundary<true, false>(g, pairs, mask, region, out, workers);
    } else {
        if (mask)
            boundary<false, true>(g, pairs, mask, region, out, workers);
        else
            boundary<false, false>(g, pairs, mask, region, out, workers);
    }
}

void class_counts(size_t n, const uint16_t* pairs, const uint16_t* previous, const uint8_t* mask,
                  uint8_t region, int64_t* out, int threads) {
    int workers = threads ? threads : omp_get_max_threads();
    workers = int(std::min<size_t>(workers, 1 + n / 65536));
    if (previous) {
        if (mask)
            histogram<true, true>(n, pairs, previous, mask, region, out, workers);
        else
            histogram<true, false>(n, pairs, previous, mask, region, out, workers);
    } else {
        if (mask)
            histogram<false, true>(n, pairs, previous, mask, region, out, workers);
        else
            histogram<false, false>(n, pairs, previous, mask, region, out, workers);
    }
}

} // namespace streamreach
