#pragma once

#include "integrator.hpp"

namespace streamreach {

// Coordinates local to a translated family. The first two select the
// column. The last is an integer shift from each seed along the given axis.
struct ColumnGrid {
    Grid shape;
    int axis;
    size_t dx, dy, dz;

    ColumnGrid(Grid g, int a) : axis(a) {
        size_t line = g.nx, plane = line * g.ny;
        shape = {a == 0 ? g.ny : g.nx, a == 2 ? g.ny : g.nz, a == 0 ? g.nx : a == 1 ? g.ny : g.nz};
        dx = a == 0 ? line : 1;
        dy = a == 2 ? line : plane;
        dz = a == 0 ? 1 : a == 1 ? line : plane;
    }

    size_t count() const { return size_t(shape.nx) * shape.ny; }
    SR_INLINE Cell original(Cell c) const {
        if (axis == 0) return {c.z, c.x, c.y};
        if (axis == 1) return {c.x, c.z, c.y};
        return c;
    }
    SR_INLINE Node local(Node v) const {
        if (axis == 0) return {v.y, v.z, v.x, 1};
        if (axis == 1) return {v.x, v.z, v.y, 1};
        return {v.x, v.y, v.z, 1};
    }
    SR_INLINE size_t base(int x, int y) const { return x * dx + y * dy; }
};

// The envelope [begin, end) covers the free samples. A gap is an
// interior terminal separating two disjoint intervals of free space.
struct Column {
    Node velocity;
    int begin, end;
    bool gaps;
    int active;
};

struct Columns {
    ColumnGrid grid;
    Column* columns;
    const uint16_t* states;
    const uint8_t* mask;
    uint16_t* out;
    float threshold2;
};

template <class Field> SR_INLINE bool build_column(Columns table, const Field& field, size_t i) {
    auto grid = table.grid;
    Cell c = unflatten(grid.shape, i);
    size_t base = grid.base(c.x, c.y);
    Node v = field.at(grid.original(c));
    int n = grid.shape.nz;
    int begin = n, end = 0, free = 0;
    int active = 0;
    for (int k = 0; k < n; ++k) {
        c.z = k;
        Node b = field.at(grid.original(c));
        // Exact translation of the sampled ODE requires identical
        // stored velocities. Even a tiny drift can accumulate over
        // many turns. Terminal IDs and the guard may differ.
        if (v.x != b.x || v.y != b.y || v.z != b.z) return false;
        size_t id = base + k * grid.dz;
        uint16_t state = seed_state(table.states[id]);
        bool selected = !table.mask || table.mask[id];
        if (!uint8_t(state)) {
            if (begin == n) begin = k;
            end = k + 1;
            ++free;
            active += selected && !state;
        }
        table.out[id] = selected ? uint16_t((state & 255) * 257) : 0;
    }
    if (!free) begin = 0;
    table.columns[i] = {grid.local(v), begin, end, free != end - begin, active};
    return true;
}

// One direction from one column. The active integer heights lie in
// [lo, hi). There may be holes for masks and previously hit targets.
struct ColumnTrace {
    Columns table;
    size_t source;
    int lo, hi, shift;
    // The interval can contain skipped seeds, interior terminals and
    // previously resolved heights. Stop once the last active seed exits.
    int remaining;

    // Write a direction only on its first hit. Any ray leaving the
    // grid also leaves the active interval, even when outside is zero.
    SR_INLINE void emit(int begin, int end, bool inside, size_t base, int delta, uint8_t outside) {
        for (int k = begin; k < end; ++k) {
            auto grid = table.grid;
            auto id = source + k * grid.dz;
            if (seed_state(table.states[id]) || (table.mask && !table.mask[id]) ||
                uint8_t(table.out[id] >> shift))
                continue;
            int z = k + delta;
            uint8_t label = outside;
            if (inside && unsigned(z) < unsigned(grid.shape.nz)) {
                label = uint8_t(table.states[base + z * grid.dz]);
                if (!label) continue;
            }
            table.out[id] |= uint16_t(label) << shift;
            if (--remaining == 0) return;
        }
    }
};

// Intersect the surviving interval of starting heights with the free
// interval of the entered column, translated back by the displacement.
// Internal obstacles give a non-contiguous set. Check its interior too,
// preserving already resolved seeds when a later column is visited.
SR_INLINE int arrival(Grid g, ColumnTrace* front, Cell c, uint8_t outside) {
    auto& f = *front;
    if (unsigned(c.x) >= unsigned(g.nx) || unsigned(c.y) >= unsigned(g.ny)) {
        f.emit(f.lo, f.hi, false, 0, 0, outside);
        return 0;
    }
    auto& dest = f.table.columns[size_t(c.y) * g.nx + c.x];
    int lo = smaller(f.hi, dest.begin - c.z);
    if (lo < f.lo) lo = f.lo;
    int hi = smaller(f.hi, dest.end - c.z);
    if (hi < lo) hi = lo;
    size_t base = f.table.grid.base(c.x, c.y);
    f.emit(f.lo, lo, true, base, c.z, outside);
    if (!f.remaining) return 0;
    f.emit(hi, f.hi, true, base, c.z, outside);
    if (!f.remaining) return 0;
    if (dest.gaps) f.emit(lo, hi, true, base, c.z, outside);
    f.lo = lo;
    f.hi = hi;
    return f.remaining ? -1 : 0;
}

// The field is independent of the local z coordinate. Interpolate
// the two varying axes, including the velocity in the third direction.
// Always walk crossed voxel faces. A terminal may occur at any height.
struct ColumnSampler {
    Grid grid;
    ColumnTrace* states;
    float threshold2;
    const Column* columns;

    SR_INLINE static Node mix(Node a, Node b, float u) {
        return {a.x + u * (b.x - a.x), a.y + u * (b.y - a.y), a.z + u * (b.z - a.z), 1};
    }
    SR_INLINE Node sample_local(Position p, Position shift) const {
        auto axis = [](float coordinate, float offset, int count) {
            auto d = local_axis(coordinate, offset);
            if (d.index < 0.f) return LocalAxis{0.f, 0.f};
            if (d.index >= count - 1) return LocalAxis{float(count - 2), 1.f};
            return d;
        };
        auto x = axis(p.x, shift.x, grid.nx);
        auto y = axis(p.y, shift.y, grid.ny);
        int a = int(x.index), b = int(y.index);
        const Column* q = columns + size_t(b) * grid.nx + a;
        Node low = mix(q[0].velocity, q[1].velocity, x.fraction);
        q += grid.nx;
        return mix(low, mix(q[0].velocity, q[1].velocity, x.fraction), y.fraction);
    }
};

SR_INLINE int solve_column(Columns table, size_t i, Options opt) {
    auto& col = table.columns[i];
    if (!col.active || !valid_norm(norm2(col.velocity), table.threshold2)) return 0;
    auto g = table.grid.shape;
    // Starting at height zero makes s.p.z the signed displacement.
    // Every translated ray crosses the same faces at the same times.
    Cell seed = unflatten(g, i);
    size_t base = table.grid.base(seed.x, seed.y);
    for (int back = 0; back < 2; ++back) {
        ColumnTrace front{table, base, col.begin, col.end, 8 * back, col.active};
        ColumnSampler field{g, &front, table.threshold2, table.columns};
        float h = back ? -opt.step : opt.step;
        State s = initialize<true>(seed, col.velocity, h);
        for (int j = 0; j < opt.max_steps; ++j) {
            int code = push<3, true>(field, s, field.sample_local(s.p, s.mid), h, opt.outside);
            if (code >= 0) break;
        }
    }
    return 2;
}
} // namespace streamreach
