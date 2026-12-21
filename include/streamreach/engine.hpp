#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace streamreach {

// OpenMP may derive the collapsed iteration count from the loop types.
// Row and tile counts can exceed 32 bits even though each axis fits in int.
using WorkIndex = std::int64_t;

// Internal axes in fastest-to-slowest order. 2D grids have nz = 1.
struct Grid {
    int nx, ny, nz;

    std::size_t size() const { return std::size_t(nx) * ny * nz; }
};

struct Input {
    Grid grid;
    const float* velocity[3];
    // Element strides of each component in fastest-to-slowest grid order.
    // Interleaved input is a contiguous NumPy array with a trailing
    // component axis. Other inputs can have arbitrary element strides.
    std::ptrdiff_t strides[3][3];
    bool interleaved;
    const float* metric[3]; // nodal inverse spacings
    const std::uint8_t* regions;
    float min_speed;
    // A series keeps the grid, terminal labels and metric fixed.
    bool reusable = false;
};

struct Options {
    int stride;
    int max_steps;
    int reuse;
    float step;
    std::uint8_t outside;
    bool wide;
    bool refined = false;
};

class Engine {
public:
    int max_stride = 1 << 22;
    bool has_terminals = false;
    virtual ~Engine() = default;
    // Replace all velocities on a reusable grid. The series owns the engine
    // exclusively and never submits another call during this operation.
    virtual void update(const Input&, int threads) = 0;
    // CPU work buffers are local to a solve. Device backends can cache
    // dense work arrays between calls while keeping the field immutable.
    virtual void release_workspace() const {}
    // Returns the number of directed integrations actually started.
    virtual std::uint64_t solve(const Options&, const std::uint8_t* mask,
                                std::uint16_t* output) const = 0;
    virtual std::uint64_t solve_columns(const Options&, int axis, const std::uint8_t* mask,
                                        std::uint16_t* output) const = 0;
    // Direct traces in request order. Each index addresses the original
    // volume but each entry in the output addresses the supplied list.
    virtual std::uint64_t solve_points(const Options&, const std::size_t* indices,
                                       std::size_t count, std::uint16_t* output) const = 0;
};

// Convert a dense byte map between C and Fortran layout. The middle
// dimension is 1 for two-dimensional maps.
void transpose_bytes(Grid input, const std::uint8_t* src, std::uint8_t* dst, int threads);

// Extract a byte map. A positive region selects hit counts, zero selects
// resolved pairs. For edges, compare counts or full pairs at resolved seeds.
void extract(Grid grid, const std::uint16_t* pairs, std::uint8_t region, bool edges,
             const std::uint8_t* mask, std::uint8_t* out, int threads);

// Count unresolved pairs followed by resolved pairs with zero, one
// and two hits on the region. With previous, write a 4 x 4 transition
// table in row-major order, with the previous class as row index.
void class_counts(std::size_t n, const std::uint16_t* pairs, const std::uint16_t* previous,
                  const std::uint8_t* mask, std::uint8_t region, std::int64_t* out, int threads);

std::unique_ptr<Engine> make_cpu(const Input&, int threads);
#ifdef STREAMREACH_WITH_CUDA
std::unique_ptr<Engine> make_cuda(const Input&, int device, int threads, bool half_storage);
int cuda_devices();
#endif

} // namespace streamreach
