#pragma once

#include "lattice.hpp"

namespace streamreach {

// The survey and the selected fine paths have the same nominal length
// budget in index units. Round the survey up to its next whole step.
inline Options survey(const Options& fine) {
    // A full path from each uncertain survey point costs more than
    // borrowing downstream. The extra evidence avoids trusting false
    // plateaus when selecting a small set of fine rays.
    constexpr float h = .75f;
    int steps = int(std::ceil(double(fine.step) * fine.max_steps / h));
    return {fine.stride, steps, 0, h, fine.outside, true};
}

// Keep a direction only where the complete neighborhood has the same
// positive label. Intersection of byte agreements is associative with
// zero absorbing. Three line passes therefore suffice for a 5^3 cube.
template <int Axis>
SR_INLINE uint16_t agreement_line(Grid g, Cell c, size_t i, const uint16_t* in) {
    int j = Axis == 0 ? c.x : Axis == 1 ? c.y : c.z;
    int n = Axis == 0 ? g.nx : Axis == 1 ? g.ny : g.nz;
    size_t stride = Axis == 0 ? 1 : Axis == 1 ? g.nx : size_t(g.nx) * g.ny;
    unsigned label = in[i], diff = 0;
    for (int d = 1; d <= 2; ++d) {
        size_t left = j >= d ? i - stride * d : i;
        size_t right = j < n - d ? i + stride * d : i;
        diff |= (in[left] ^ label) | (in[right] ^ label);
    }
    return uint16_t(label & ~((diff & forward_bits ? forward_bits : 0) |
                              (diff & backward_bits ? backward_bits : 0)));
}

// The first difference of the two most recent midpoint increments
// supplies the extra state for second-difference quadrature. Guide
// probes need only the most recent label, not two points on the arc.
struct FineHistory {
    Position change{};
    int previous = -1;
};

struct Guide {
    const uint16_t* data;
};

// The temporary line passes overwrite the survey. Reconstruct fixed seeds
// from the original state. Every zero at a moving seed needs another trace.
SR_INLINE Prediction select_fine(size_t i, const uint16_t* states, const uint8_t* mask,
                                 const uint16_t* guide) {
    uint16_t state = seed_state(states[i]);
    if ((mask && !mask[i]) || state == stationary) return {0, 0};
    if (state) return {uint16_t(state * 257u), 0};
    uint16_t value = guide ? guide[i] : 0;
    return {value, uint16_t((value & forward_bits ? 0 : forward_bits) |
                            (value & backward_bits ? 0 : backward_bits))};
}

// The guide is immutable during the entire second pass. It may shorten
// a fine path only after two consecutive matching positive probes.
template <int Dim>
SR_INLINE int probe(Guide guide, Grid g, FineHistory& history, Position p, Position error,
                    bool back, const Options&) {
    auto coord = [](float p, float e) {
        float low = floorf(p);
        return int(low) + nearest((p - low) - e);
    };
    Cell cell{coord(p.x, error.x), coord(p.y, error.y), Dim == 3 ? coord(p.z, error.z) : 0};
    int label = 0;
    if (unsigned(cell.x) < unsigned(g.nx) && unsigned(cell.y) < unsigned(g.ny) &&
        unsigned(cell.z) < unsigned(g.nz))
        label = (guide.data[index(g, cell)] >> (back ? 8 : 0)) & 255;
    bool accept = label && history.previous == label;
    history.previous = label;
    return accept ? label : -1;
}

} // namespace streamreach
