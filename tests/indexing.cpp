// Large-grid integer index tests need no field allocations.
#include "lattice.hpp"

#include <array>
#include <cstdint>
#include <iostream>

using namespace streamreach;

// Reproduce the collapsed OpenMP loop with a count above 2^32. An
// optimized build can count each static partition in constant time.
static bool check_work_count(Grid g, int depth) {
    // Match the CPU's tiled 3D loop, including a partial last tile.
    constexpr int tx = 32, ty = 4;
    std::uint64_t count = 0;
#pragma omp parallel for collapse(3) schedule(static) num_threads(2) reduction(+ : count)
    for (WorkIndex z = 0; z < g.nz; z += depth) {
        for (int y = 0; y < g.ny; y += ty) {
            for (int first = 0; first < g.nx; first += tx) ++count;
        }
    }
    auto tiles = [](int n, int d) { return std::uint64_t((n - 1) / d + 1); };
    return count == tiles(g.nx, tx) * tiles(g.ny, ty) * tiles(g.nz, depth);
}

int main() {
    if (sizeof(size_t) < 8) return 77;
    if (!check_work_count({4, 262143, 1048577}, 16)) return 4;
    for (int depth : {1, 2, 4, 8, 16})
        if (!check_work_count({129, 93, 77}, depth)) return 5;
    using U = std::uint64_t;
    constexpr U boundary = U(1) << 31;
    constexpr std::array<Grid, 4> shapes{{
        {4096, 2048, 1025},
        {4, 131072, 65536},
        {65537, 131071, 1},
        {2051, 2049, 3011},
    }};
    for (Grid g : shapes) {
        U n = U(g.nx) * g.ny * g.nz;
        if (g.size() != n) return 1;
        for (U i : {U(0), boundary - 1, boundary, boundary * 2, boundary * 3, n - 1}) {
            Cell c = unflatten(g, size_t(i));
            if (c.x != int(i % g.nx) || c.y != int(i / g.nx % g.ny) ||
                c.z != int(i / (U(g.nx) * g.ny)) || index(g, c) != i) {
                std::cerr << "Index round trip failed at " << i << '\n';
                return 2;
            }
        }
        for (int stride : {1, 2, 4, 8, 16, 32}) {
            Level level(g, stride, stride);
            Cell last = unflatten(level.shape, level.shape.size() - 1);
            Cell p{location(last.x, g.nx, stride), location(last.y, g.ny, stride),
                   location(last.z, g.nz, stride)};
            if (index(g, p) != n - 1) return 3;
        }
    }
}
