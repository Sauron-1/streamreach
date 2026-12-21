#pragma once

#include "refinement.hpp"
#include <type_traits>

namespace streamreach {

SR_INLINE int sign(int v) {
    return (v > 0) - (v < 0);
}

// A single ray can stop at the first entered terminal. The column
// solver supplies a different arrival handler for translated rays.
SR_INLINE int arrival(Grid g, const uint16_t* states, Cell a, uint8_t outside) {
    if (unsigned(a.x) >= unsigned(g.nx) || unsigned(a.y) >= unsigned(g.ny) ||
        unsigned(a.z) >= unsigned(g.nz))
        return outside;
    uint8_t hit = uint8_t(states[index(g, a)]);
    return hit ? hit : -1;
}

// Visit all entered voxels in chronological order along the numerical chord.
// At a simultaneous crossing enter the diagonal neighbor. Touching a corner
// does not count as entering the side voxels. A zero is a valid exit code.
template <int Dim, class Handler>
SR_INLINE int cross_segment(Grid g, Handler states, Position p, Position q, uint8_t outside,
                            Cell origin = {}) {
    Cell a{nearest(p.x), nearest(p.y), Dim == 3 ? nearest(p.z) : 0};
    Cell b{nearest(q.x), nearest(q.y), Dim == 3 ? nearest(q.z) : 0};
    for (;;) {
        int dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
        if (!(dx | dy | dz)) return -1;
        if ((dx != 0) + (dy != 0) + (dz != 0) == 1) {
            a.x += sign(dx);
            a.y += sign(dy);
            a.z += sign(dz);
        } else {
            float tx = dx ? (a.x + .5f * sign(dx) - p.x) / (q.x - p.x) : 2.f;
            float ty = dy ? (a.y + .5f * sign(dy) - p.y) / (q.y - p.y) : 2.f;
            float tz = dz ? (a.z + .5f * sign(dz) - p.z) / (q.z - p.z) : 2.f;
            float first = fminf(tx, fminf(ty, tz));
            if (tx <= first) a.x += sign(dx);
            if (ty <= first) a.y += sign(dy);
            if (tz <= first) a.z += sign(dz);
        }
        int hit = arrival(g, states, Cell{a.x + origin.x, a.y + origin.y, a.z + origin.z}, outside);
        if (hit >= 0) return hit;
    }
}

// Use subcell coordinates when the upper bound on float32 spacing
// would exceed 1/256 of a step. A corrected fine path always uses them.
inline bool local_coordinates(Grid g, float h) {
    float limit = h * 32768.f;
    return g.nx > limit || g.ny > limit || g.nz > limit;
}

// Adding a small prediction to a large index loses the fractional
// interpolation coordinate. Split at a nearby integer first. The
// increment includes the compensated position's low bits.
struct LocalAxis {
    float index, fraction;
};

SR_INLINE LocalAxis local_axis(float p, float shift) {
    float base = floorf(p);
    float value = (p - base) + shift;
    float cell = floorf(value);
    return {base + cell, value - cell};
}

SR_INLINE Position difference(Position v, Position error) {
    return {v.x - error.x, v.y - error.y, v.z - error.z, 0.f};
}

// Measure the chord relative to the starting cell. The error terms
// are both signed as in the compensated update, exact = stored - error.
template <int Dim, class Handler>
SR_INLINE int cross_local(Grid g, Handler states, Position p, Position error, Position q,
                          Position next_error, uint8_t outside) {
    Cell base{int(p.x), int(p.y), int(p.z)};
    Position origin = point(base);
    auto a = difference(difference(p, origin), error);
    auto b = difference(difference(q, origin), next_error);
    return cross_segment<Dim>(g, states, a, b, outside, base);
}

SR_INLINE float scale(float h, float b2) {
#ifdef __CUDA_ARCH__
    return h * rsqrtf(b2);
#else
    return h / sqrtf(b2);
#endif
}

SR_INLINE Position displacement(Node v, float dt) {
    return {v.x * dt, v.y * dt, v.z * dt, 0.f};
}

SR_INLINE Position translate(Position p, Position dv) {
    return {p.x + dv.x, p.y + dv.y, p.z + dv.z, 0.f};
}

// The previous two normalized increments are sampled at times -1/2 and -3/2
// relative to q. Integrating their linear fit over the next half step gives
// weights 7/8 and -3/8. Only one new field sample per ordinary full step.
SR_INLINE Position predict_next(Position q, Position current, Position previous) {
    return {q.x + (.875f * current.x - .375f * previous.x),
            q.y + (.875f * current.y - .375f * previous.y),
            q.z + (.875f * current.z - .375f * previous.z), 0.f};
}

struct State {
    // In local coordinates, mid is the displacement from rounded p to
    // the predicted midpoint. Otherwise it is the absolute position.
    Position p, mid, prev;
    Position correction{};
};

template <class Cache>
using PathHistory = std::conditional_t<std::is_same_v<Cache, Guide>, FineHistory, ProbeState>;

template <class Cache> SR_INLINE PathHistory<Cache> start_history(const State& s) {
    if constexpr (std::is_same_v<Cache, Guide>)
        return {};
    else
        return {s.p, s.prev};
}

// Smooth midpoint quadrature misses 1/24 of the second difference.
// At a jump of the tangent derivative the coefficient depends on the
// position of the interpolation plane between two midpoint samples.
// With a single jump at fraction a the weight is (a - 1/2)^2 / 2.
// Either neighboring midpoint gives the same weight by symmetry.
// Prefer the axis with the largest estimated displacement beyond
// the plane when more than one could contribute.
template <int Dim>
SR_INLINE float midpoint_weight(Position p, Position d, Position change, Position error) {
    auto gap = [](float p, float v, float dv, float err) {
        float offset = ((p - nearbyintf(p)) - err - .5f * v) - .125f * dv;
        return fabsf(v) - fabsf(offset);
    };
    float x = gap(p.x, d.x, change.x, error.x), y = gap(p.y, d.y, change.y, error.y);
    float best = fmaxf(x, y);
    float size = x > y ? fabsf(d.x) : fabsf(d.y);
    if constexpr (Dim == 3) {
        float z = gap(p.z, d.z, change.z, error.z);
        if (z > best) size = fabsf(d.z);
        best = fmaxf(z, best);
    }
    if (best <= FLT_MIN) return 1.f / 24;
#ifdef __CUDA_ARCH__
    float t = __fdividef(best, size) - .5f;
#else
    float t = best / size - .5f;
#endif
    return .5f * t * t;
}

// Extrapolate the two latest midpoint tangents to the endpoint. The
// predicted half-step already holds 7/8 of the last minus 3/8 of the
// preceding increment, so no extra per-ray vector is needed.
template <bool Local> SR_INLINE Position end_tangent(const State& s) {
    Position shift = Local ? translate(s.mid, s.correction) : difference(s.mid, s.p);
    return {s.prev.x / 3.f + (4.f / 3.f) * shift.x, s.prev.y / 3.f + (4.f / 3.f) * shift.y,
            s.prev.z / 3.f + (4.f / 3.f) * shift.z, 0.f};
}

template <class Cache, bool Local> SR_INLINE Position probe_data(const State& s) {
    if constexpr (std::is_same_v<Cache, Guide>)
        return s.correction;
    else
        return end_tangent<Local>(s);
}
template <bool Local> SR_INLINE State initialize(Cell seed, Node a, float h) {
    Position p = point(seed);
    float dt = scale(h, norm2(a));
    Position first = displacement(a, .5f * dt);
    return {p, Local ? first : translate(p, first), displacement(a, dt)};
}

// Both ends of the chord must be within 1.25 of the field sample along
// each axis. The previous increment bounds the start automatically. Thus a
// crossed voxel's center lies within 1.75 of the sample in every coordinate,
// giving positive interpolation weight to its one-voxel guard. Larger
// prediction errors trigger a fresh midpoint step guarded at the start.
constexpr float guard_distance = 1.25f;

SR_INLINE bool near_prediction(Position q, Position m) {
    return fabsf(q.x - m.x) <= guard_distance && fabsf(q.y - m.y) <= guard_distance &&
           fabsf(q.z - m.z) <= guard_distance;
}

template <int Dim, class Sampler>
SR_INLINE int restart(const Sampler& field, State& s, float h, uint8_t outside) {
    Node a = field.sample(s.p);
    float a2 = norm2(a);
    if (!valid_norm(a2, field.threshold2)) return 0;
    Position mid = translate(s.p, displacement(a, scale(.5f * h, a2)));
    Node v = field.sample(mid);
    float m2 = norm2(v);
    if (!valid_norm(m2, field.threshold2)) {
        int hit = cross_segment<Dim>(field.grid, field.states, s.p, mid, outside);
        return hit > 0 ? hit : 0;
    }
    Position ds = displacement(v, scale(h, m2));
    Position q = translate(s.p, ds);
    if (a.guard > 0.f) {
        int hit = cross_segment<Dim>(field.grid, field.states, s.p, q, outside);
        if (hit >= 0) return hit;
    }
    s = {q, predict_next(q, ds, ds), ds};
    return -1;
}

// A rare invalid prediction needs fresh samples at the start and
// midpoint. Preserve the fractional displacement in this path too.
template <int Dim, class Sampler>
SR_INLINE int restart_local(const Sampler& field, State& s, float h, uint8_t outside) {
    Position low = difference({}, s.correction);
    Node a = field.sample_local(s.p, low);
    float a2 = norm2(a);
    if (!valid_norm(a2, field.threshold2)) return 0;
    auto shift = translate(low, displacement(a, scale(.5f * h, a2)));
    Node v = field.sample_local(s.p, shift);
    float m2 = norm2(v);
    bool valid = valid_norm(m2, field.threshold2);
    auto ds = valid ? displacement(v, scale(h, m2)) : Position{};
    auto adj = valid ? translate(low, ds) : shift;
    Position q = translate(s.p, adj);
    auto error = difference(difference(q, s.p), adj);
    // A retry is rare. Always check the chord here.
    int hit = cross_local<Dim>(field.grid, field.states, s.p, s.correction, q, error, outside);
    if (hit >= 0) return hit;
    if (!valid) return 0;
    s = {q, difference(predict_next({}, ds, ds), error), ds, error};
    return -1;
}

// -1 continues a path, 0 is unknown and 1..255 identify terminals.
template <int Dim, bool Local, class Sampler, class History = ProbeState>
SR_INLINE int push(const Sampler& field, State& s, Node v, float h, uint8_t outside,
                   History* history = nullptr) {
    constexpr bool fine = std::is_same_v<History, FineHistory>;
    static_assert(!fine || Local);
    auto retry = [&]() {
        if constexpr (fine) history->change = {};
        if constexpr (Local)
            return restart_local<Dim>(field, s, h, outside);
        else
            return restart<Dim>(field, s, h, outside);
    };
    float m2 = norm2(v);
    if (!valid_norm(m2, field.threshold2)) return retry();
    Position ds = displacement(v, scale(h, m2));
    // Retain the low bits lost when a small increment is added to a
    // large grid coordinate. Accumulated phase drift is otherwise measurable
    // even on a constant-pitch helix when the step is made smaller.
    auto correction = s.correction;
    Position prediction{};
    if constexpr (Local) prediction = predict_next({}, ds, s.prev);
    if constexpr (fine) {
        auto& diff = history->change;
        float weight = midpoint_weight<Dim>(s.p, s.prev, diff, correction);
        auto update = [&](float d, float last, float& change, float& error, float& shift) {
            float delta = d - last;
            float second = delta - change;
            // The extra 1/3 integrates the quadratic through the
            // last three midpoint tangents over the next half step.
            shift += second * (1.f / 3);
            error -= weight * second;
            change = delta;
        };
        update(ds.x, s.prev.x, diff.x, correction.x, prediction.x);
        update(ds.y, s.prev.y, diff.y, correction.y, prediction.y);
        if constexpr (Dim == 3) update(ds.z, s.prev.z, diff.z, correction.z, prediction.z);
    }
    Position adj{ds.x - correction.x, ds.y - correction.y, ds.z - correction.z, 0.f};
    Position q = translate(s.p, adj);
    Position next_error{(q.x - s.p.x) - adj.x, (q.y - s.p.y) - adj.y, (q.z - s.p.z) - adj.z, 0.f};
    if constexpr (Local) {
        if constexpr (!fine)
            if (fabsf(h) > .375f && !near_prediction(adj, s.mid)) return retry();
        // A fine prediction relative to the corrected starting position
        // has norm at most (1.25+4/3) h. The advance is at most 1.5 h.
        // Together they span less than 1.03 at the maximum step 0.25.
        if (v.guard > 0.f) {
            int hit = cross_local<Dim>(field.grid, field.states, s.p, s.correction, q, next_error,
                                       outside);
            if (hit >= 0) return hit;
        }
        s = {q, difference(prediction, next_error), ds, next_error};
    } else {
        if (fabsf(h) > .375f && !near_prediction(q, s.mid)) return retry();
        if (v.guard > 0.f) {
            int hit = cross_segment<Dim>(field.grid, field.states, s.p, q, outside);
            if (hit >= 0) return hit;
        }
        s = {q, predict_next(q, ds, s.prev), ds, next_error};
    }
    return -1;
}

template <int Dim, bool Local, class Sampler, class Cache>
SR_INLINE uint8_t trace(const Sampler& field, Cell seed, float h, Options opt, Cache memo) {
    Node v = field.at(seed);
    if (!valid_norm(norm2(v), field.threshold2)) return 0;
    State s = initialize<Local>(seed, v, h);
    auto history = start_history<Cache>(s);
    Position residual{};
    // Keep the inner loop independent of the lattice and its probe schedule.
    int interval = memo.data ? opt.reuse : opt.max_steps;
    int left = opt.max_steps;
    while (left > 0) {
        int steps = smaller(interval, left);
        left -= steps;
        for (int i = 0; i < steps; ++i) {
            Node sample;
            if constexpr (Local)
                sample = field.sample_local(s.p, s.mid);
            else
                sample = field.sample_step(s.mid, residual);
            int hit = push<Dim, Local>(field, s, sample, h, opt.outside, &history);
            if (hit >= 0) return uint8_t(hit);
        }
        if (steps == interval && memo.data) {
            int known = probe<Dim>(memo, field.grid, history, s.p, probe_data<Cache, Local>(s),
                                   h < 0.f, opt);
            if (known >= 0) return uint8_t(known);
        }
    }
    return 0;
}

} // namespace streamreach
