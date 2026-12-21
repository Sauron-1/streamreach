#pragma once

#include "grid.hpp"

namespace streamreach {

// All levels include the final node, even on a short last interval.
struct Level {
    Grid shape;
    int step;
    bool first, wide;

    Level(Grid g, int s, int initial, bool broad = false)
        : shape{(g.nx - 2) / s + 2, (g.ny - 2) / s + 2, g.nz == 1 ? 1 : (g.nz - 2) / s + 2},
          step(s), first(s == initial), wide(broad || s >= 4) {}
};

struct Prediction {
    uint16_t value;   // consensus labels with the uncertain bytes cleared
    uint16_t missing; // one set byte per direction requiring integration
};

struct Range {
    int lo, hi;
};

SR_INLINE int location(int i, int n, int step) {
    return smaller(i * step, n - 1);
}

// Narrow check. The last parent interval can be shorter than the others.
SR_INLINE Range bracket(int p, int n, int s, bool split) {
    return split ? Range{p - s, smaller(p + s, n - 1)} : Range{p, p};
}

// The high half records which bits differ anywhere in the donor box.
// A masked donor invalidates both directions. A genuine zero is a result.
SR_INLINE uint32_t consensus(Grid g, Range x, Range y, Range z, int spacing, const uint16_t* out,
                             const uint8_t* mask) {
    uint16_t first = out[index(g, {x.lo, y.lo, z.lo})];
    uint16_t diff = 0;
    for (int k = z.lo;; k += spacing) {
        int iz = smaller(k, z.hi);
        for (int j = y.lo;; j += spacing) {
            size_t row = index(g, {0, smaller(j, y.hi), iz});
            for (int i = x.lo;; i += spacing) {
                size_t id = row + smaller(i, x.hi);
                diff |= first ^ out[id];
                if (mask && !mask[id]) diff = 0xffff;
                if (i >= x.hi) break;
            }
            if (j >= y.hi) break;
        }
        if (k >= z.hi) break;
    }
    return (uint32_t(diff) << 16) | first;
}

// Cache agreement around a coarse node (wide) or across a coarse interval
// (fast). Each integration can then probe the cache with one read.
struct Memo {
    Grid shape;
    int shift;
    float offset;
    uint32_t* data;
};

// One agreement bit per direction for the full box and three more for
// its low faces. The lower bytes always hold the labels at the same node.
constexpr uint32_t whole = 0x00010000u;
constexpr uint32_t both_whole = 0x01010000u;
// Use three spare bits for axes with a risk of rotational aliasing.
constexpr unsigned rotation_shift = 20;
constexpr uint32_t rotation_mask = 7u << rotation_shift;

// Each level writes precisely the samples that did not exist on its parent.
// All reads are from the complete parent level.
SR_INLINE bool classify(Grid g, Level level, Memo memo, Cell ordinal, const uint16_t* states,
                        const uint8_t* mask, const uint16_t* out, Cell& p, size_t& id,
                        Prediction& prediction) {
    int s = level.step;
    p = {location(ordinal.x, g.nx, s), location(ordinal.y, g.ny, s), location(ordinal.z, g.nz, s)};
    bool mx = (ordinal.x & 1) && p.x < g.nx - 1;
    bool my = (ordinal.y & 1) && p.y < g.ny - 1;
    bool mz = (ordinal.z & 1) && p.z < g.nz - 1;
    if (!level.first && !(mx || my || mz)) return false;

    id = index(g, p);
    uint16_t state = seed_state(states[id]);
    if ((mask && !mask[id]) || state == stationary) {
        prediction = {0, 0};
    } else if (state) {
        prediction = {uint16_t(state * 257u), 0};
    } else if (level.first) {
        prediction = {0, 0xffff};
    } else {
        // The last coordinate is always a parent, even at an odd index.
        Cell lo{(ordinal.x + (p.x == g.nx - 1)) / 2, (ordinal.y + (p.y == g.ny - 1)) / 2,
                (ordinal.z + (p.z == g.nz - 1)) / 2};
        uint32_t value = memo.data[index(memo.shape, lo)];
        unsigned split = unsigned(mx) | (unsigned(my) << 1) | (unsigned(mz) << 2);
        if ((value >> rotation_shift) & split) {
            prediction = {0, 0xffff};
            return true;
        }
        if (level.wide) {
            // Intersect agreement flags, not region IDs. The overlapping
            // boxes share the low parent, so each accepted direction has
            // the same label throughout the union (up to 4 x 4 x 4).
            uint32_t good = value;
            for (int k = 0; k <= int(mz); ++k)
                for (int j = 0; j <= int(my); ++j)
                    for (int i = 0; i <= int(mx); ++i)
                        good &= memo.data[index(memo.shape, {lo.x + i, lo.y + j, lo.z + k})];
            uint16_t missing =
                ((good & whole) ? 0 : forward_bits) | ((good & (whole << 8)) ? 0 : backward_bits);
            prediction = {uint16_t(value & ~missing), missing};
            return true;
        }
        // A unanimous box also covers each narrow edge or face.
        if ((value & both_whole) == both_whole) {
            prediction = {uint16_t(value), 0};
            return true;
        }
        uint32_t agreement = consensus(g, bracket(p.x, g.nx, s, mx), bracket(p.y, g.ny, s, my),
                                       bracket(p.z, g.nz, s, mz), 2 * s, out, mask);
        uint16_t diff = uint16_t(agreement >> 16);
        uint16_t missing = ((diff & forward_bits) ? forward_bits : 0) |
                           ((diff & backward_bits) ? backward_bits : 0);
        prediction = {uint16_t(agreement & ~missing), missing};
    }
    return true;
}

inline Memo make_memo(Grid g, int spacing, bool wide, uint32_t* data) {
    int shift = 0;
    for (int s = spacing; s > 1; s /= 2) ++shift;
    return {Level(g, spacing, spacing).shape, shift, wide ? spacing * .5f : 0.f, data};
}

SR_INLINE Range neighborhood(int i, int n, int spacing, bool wide) {
    int p = location(i, n, spacing);
    int lo = wide && p ? (p - 1) & -spacing : p;
    return {lo, smaller(p + spacing, n - 1)};
}

SR_INLINE uint32_t agreement_bits(uint32_t summary) {
    uint32_t flags = (summary & 0x00ff0000u) ? 0 : whole;
    if (!(summary & 0xff000000u)) flags |= whole << 8;
    return flags;
}

// On a tight helix, a parent interval can span a complete turn. Its
// endpoints then agree even when the midpoint hits a different sector.
// Estimate projected turning from tangents one index unit apart. Compare
// with the drift along the rotation axis over one parent interval. A
// rapidly changing axial speed is a poor pitch estimate, so damp the test
// in that case. This is a sampling heuristic, not a curvature bound.
SR_INLINE bool undersampled(float turn, float drift, float next_drift, float spacing,
                            float damping = 16.f) {
    return drift != 0.f &&
           fabsf(turn) * spacing > 1.5f * (fabsf(drift) + damping * fabsf(next_drift - drift));
}

template <class Field>
SR_INLINE unsigned rotation_axes(const Field& field, Cell seed, int spacing, bool shear) {
    Node a = field.at(seed);
    float a2 = norm2(a);
    if (!valid_norm(a2, field.threshold2)) return 0;
    float inv = 1.f / sqrtf(a2);
    float x = a.x * inv, y = a.y * inv, z = a.z * inv;
    Node v = field.sample({seed.x + x, seed.y + y, seed.z + z, 0.f});
    float v2 = norm2(v);
    if (!valid_norm(v2, field.threshold2)) return 0;
    // Scale both sides by |v| to avoid a second normalization.
    float speed = sqrtf(v2);
    float tx = y * v.z - z * v.y, ty = z * v.x - x * v.z, tz = x * v.y - y * v.x;
    // Narrow stencils can also alias across the rotation axis when the
    // pitch varies. Reject all splits for a sustained turn. Look over
    // eight intervals but require a much steadier axial drift.
    if (shear && (undersampled(tx, x * speed, v.x, 8 * spacing, 1024.f) ||
                  undersampled(ty, y * speed, v.y, 8 * spacing, 1024.f) ||
                  undersampled(tz, z * speed, v.z, 8 * spacing, 1024.f)))
        return 7;
    bool bx = undersampled(tx, x * speed, v.x, spacing);
    bool by = undersampled(ty, y * speed, v.y, spacing);
    bool bz = undersampled(tz, z * speed, v.z, spacing);
    return unsigned(bx) | (unsigned(by) << 1) | (unsigned(bz) << 2);
}

SR_INLINE float square(float x) {
    return x * x;
}

// Detect differential rotation using the symmetric and antisymmetric
// parts of the local velocity gradient. Rigid rotation has zero strain.
// A curl too small to matter over this interval is ignored.
template <class Field> SR_INLINE bool sheared_rotation(const Field& field, Cell p, float step) {
    Grid g = field.grid;
    if (p.x == g.nx - 1 || p.y == g.ny - 1 || p.z == g.nz - 1) return true;
    Node a = field.at(p);
    Node b = field.at({p.x + 1, p.y, p.z});
    Node c = field.at({p.x, p.y + 1, p.z});
    Node d = field.at({p.x, p.y, p.z + 1});
    Position x{b.x - a.x, b.y - a.y, b.z - a.z, 0.f};
    Position y{c.x - a.x, c.y - a.y, c.z - a.z, 0.f};
    Position z{d.x - a.x, d.y - a.y, d.z - a.z, 0.f};
    float strain = 2.f * (square(x.x) + square(y.y) + square(z.z)) + square(x.y + y.x) +
                   square(y.z + z.y) + square(z.x + x.z);
    float curl = square(x.y - y.x) + square(y.z - z.y) + square(z.x - x.z);
    return strain > square(1.f / 16.f) * curl && curl * step * step > 1.e-8f * norm2(a);
}

// Packed CPU labels are read repeatedly from the same three parent
// rows. The interior has no clipped intervals or missing samples.
SR_INLINE uint32_t regular_cube(Grid g, Cell p, int step, const uint16_t* out) {
    ptrdiff_t line = ptrdiff_t(g.nx) * step;
    ptrdiff_t plane = line * g.ny;
    const auto* center = out + index(g, p);
    uint32_t first = center[-plane - line - step];
    auto row = [&](const uint16_t* a) {
        return (first ^ a[-step]) | (first ^ a[0]) | (first ^ a[step]);
    };
    auto layer = [&](const uint16_t* a) { return row(a - line) | row(a) | row(a + line); };
    uint32_t differences = layer(center - plane) | layer(center) | layer(center + plane);
    return first | (differences << 16);
}

template <int Dim, bool FastInterior = false, class Field>
SR_INLINE void fill_memo(const Field& field, Memo memo, Cell t, const uint16_t* out,
                         const uint8_t* mask) {
    Grid g = field.grid;
    int step = 1 << memo.shift;
    bool wide = memo.offset != 0.f;
    Cell p{location(t.x, g.nx, step), location(t.y, g.ny, step), location(t.z, g.nz, step)};
    Range x = neighborhood(t.x, g.nx, step, wide);
    Range y = neighborhood(t.y, g.ny, step, wide);
    Range z = neighborhood(t.z, g.nz, step, wide);
    uint32_t summary;
    if (FastInterior && Dim == 3 && wide && !mask && p.x >= step && p.x < g.nx - step &&
        p.y >= step && p.y < g.ny - step && p.z >= step && p.z < g.nz - step)
        summary = regular_cube(g, p, step, out);
    else
        summary = consensus(g, x, y, z, step, out, mask);
    uint32_t flags = agreement_bits(summary);
    uint32_t labels = summary & 0xffffu;
    if (flags == both_whole) {
        flags *= 15u; // unanimity on the box implies unanimity on each face
    } else {
        labels = out[index(g, p)];
        x.lo = p.x;
        y.lo = p.y;
        z.lo = p.z;
        flags |= agreement_bits(consensus(g, {p.x, p.x}, y, z, step, out, mask)) << 1;
        flags |= agreement_bits(consensus(g, x, {p.y, p.y}, z, step, out, mask)) << 2;
        if (g.nz > 1) flags |= agreement_bits(consensus(g, x, y, {p.z, p.z}, step, out, mask)) << 3;
    }
    bool shear = Dim == 3 && !wide && sheared_rotation(field, p, step);
    unsigned axes = Dim == 3 && labels ? rotation_axes(field, p, step, shear) : 0;
    if (axes) {
        // A crossing of the plane normal to the flagged axis still has
        // support in its other two coordinates. With two flags no face is safe.
        unsigned face = (axes & (axes - 1)) ? 0 : axes << 1;
        flags &= both_whole * (1u | face);
    }
    // Differential rotation can fold the map within a single face.
    // Wide agreement already protects whole boxes away from tight turns.
    bool check_face = (flags & (14u * both_whole)) && (axes || (flags & both_whole) != both_whole);
    if (shear || (Dim == 3 && wide && check_face && sheared_rotation(field, p, step)))
        flags &= both_whole;
    memo.data[index(memo.shape, t)] = labels | flags | (axes << rotation_shift);
}

// When the path crosses a coarse grid plane we can consult the donors on
// that plane. This matters for long helices with rapidly changing labels in
// the axial direction. A box spanning two such planes rarely agrees.
template <int Axis>
SR_INLINE int plane_probe(Memo memo, Grid g, Position q, Position chord, Position bend, bool back) {
    int step = 1 << memo.shift;
    int n = Axis == 0 ? g.nx : Axis == 1 ? g.ny : g.nz;
    float p = Axis == 0 ? q.x : Axis == 1 ? q.y : q.z;
    float d = Axis == 0 ? chord.x : Axis == 1 ? chord.y : chord.z;
    float b = Axis == 0 ? bend.x : Axis == 1 ? bend.y : bend.z;
    // Choose the plane closest to the middle of the chord. Reject tangencies
    // and a non-monotone or poorly conditioned intersection.
    int m = int(p + .5f * d + .5f * step) >> memo.shift;
    float delta = location(m, n, step) - p;
    if (d == 0.f || delta * d < 0.f || fabsf(delta) > fabsf(d) || fabsf(b) > .75f * fabsf(d))
        return -1;

    // X(t) = q + t*chord - t*(1-t)*bend, t from the new point to the old.
    // Solve X_axis(t) = plane, using the root stable for small curvature.
    float u = delta / d, beta = b / d;
    float a = 1.f - beta;
    float t = 2.f * u / (a + sqrtf(a * a + 4.f * beta * u));
    float c = t * (1.f - t);
    Position at{q.x + t * chord.x - c * bend.x, q.y + t * chord.y - c * bend.y,
                q.z + t * chord.z - c * bend.z, 0.f};
    if (!(at.x >= 0 && at.x <= g.nx - 1 && at.y >= 0 && at.y <= g.ny - 1 && at.z >= 0 &&
          at.z <= g.nz - 1))
        return -1;
    Cell cell{Axis == 0 ? m : int(at.x) >> memo.shift, Axis == 1 ? m : int(at.y) >> memo.shift,
              Axis == 2 ? m : int(at.z) >> memo.shift};
    uint32_t entry = memo.data[index(memo.shape, cell)] >> (back ? 8 : 0);
    return (entry & (whole << (1 + Axis))) ? int(entry & 255) : -1;
}

SR_INLINE Cell probe_cell(Memo memo, Position p) {
    // A ray here is inside the outer half-cell. Conversion toward zero
    // handles the negative edge and the last short interval is valid.
    return {int(p.x + memo.offset) >> memo.shift, int(p.y + memo.offset) >> memo.shift,
            int(p.z + memo.offset) >> memo.shift};
}

struct ProbeState {
    Position anchor, tangent;
    int previous = -1;
};

template <int Dim>
SR_INLINE int probe(Memo memo, Grid g, ProbeState& history, Position p, Position ds, bool back,
                    const Options& opt) {
    Cell c = probe_cell(memo, p);
    uint32_t raw = memo.data[index(memo.shape, c)];
    uint32_t entry = raw >> (back ? 8 : 0);
    if ((entry & whole) && !(raw & rotation_mask)) {
        // Require confirmation on the coarser balanced levels. A wrong
        // answer here can propagate to many descendants.
        int candidate = int(entry & 255);
        bool accept = !opt.wide || memo.shift == 1 || history.previous == candidate;
        history = {p, ds, candidate};
        return accept ? candidate : -1;
    }
    history.previous = -1;

    // Use a face only for short, smoothly bending arcs. The chord must
    // span nearly the full arclength, and its direction must agree with
    // the average tangent to within 0.0035 rad (0.02 in fast mode).
    float length = opt.step * opt.reuse;
    if (length > 32.f) return -1;
    Position q = history.anchor, old = history.tangent;
    history = {p, ds};
    Position v{q.x - p.x, q.y - p.y, q.z - p.z, 0.f};
    float chord2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (chord2 < .9f * length * length) return -1;
    Position mean{old.x + ds.x, old.y + ds.y, old.z + ds.z, 0.f};
    if (v.x * mean.x + v.y * mean.y + v.z * mean.z >= 0.f) return -1;
    float x = v.y * mean.z - v.z * mean.y;
    float y = v.z * mean.x - v.x * mean.z;
    float z = v.x * mean.y - v.y * mean.x;
    float tangent2 = mean.x * mean.x + mean.y * mean.y + mean.z * mean.z;
    float tolerance = opt.wide ? .0035f : .02f;
    if (x * x + y * y + z * z > tolerance * tolerance * chord2 * tangent2) return -1;

    float half = .5f * opt.reuse;
    Position bend{half * (ds.x - old.x), half * (ds.y - old.y), half * (ds.z - old.z), 0.f};
    int hit = plane_probe<0>(memo, g, p, v, bend, back);
    if (hit >= 0) return hit;
    hit = plane_probe<1>(memo, g, p, v, bend, back);
    if (hit >= 0) return hit;
    return Dim == 2 ? -1 : plane_probe<2>(memo, g, p, v, bend, back);
}

} // namespace streamreach
