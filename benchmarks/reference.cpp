// Independent validation tool, deliberately separate from the production integrator.
// Fixed-step, Euclidean arc length RK4 in double precision. 3D C-order inputs.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using V = std::array<double, 3>;
using I = std::array<int, 3>;
using Sample = std::array<float, 3>;
template <class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

struct Reference {
    I n;
    std::vector<Sample> v;
    const uint8_t* labels;

    size_t id(const I& a) const { return (size_t(a[0]) * n[1] + a[1]) * n[2] + a[2]; }

    // Trilinear weights in double. Clamp the last half-cell on each face.
    V slope(const V& p) const {
        I i;
        V t;
        for (int d = 0; d < 3; ++d) {
            double s = std::clamp(p[d], 0., double(n[d] - 1));
            i[d] = std::min(int(s), n[d] - 2);
            t[d] = s - i[d];
        }
        V u{};
        size_t k = id(i);
        for (int x = 0; x <= 1; ++x)
            for (int y = 0; y <= 1; ++y) {
                size_t j = k + (x * n[1] + y) * n[2];
                double w = (x ? t[0] : 1 - t[0]) * (y ? t[1] : 1 - t[1]);
                for (int d = 0; d < 3; ++d) u[d] += w * ((1 - t[2]) * v[j][d] + t[2] * v[j + 1][d]);
            }
        double l = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        if (!(l > 0) || !std::isfinite(l)) return {};
        for (double& x : u) x /= l;
        return u;
    }

    static V add(const V& p, const V& k, double dt) {
        return {p[0] + dt * k[0], p[1] + dt * k[1], p[2] + dt * k[2]};
    }

    // Walk grid planes in order along this short RK chord. Ignore point-only
    // contacts at simultaneous crossings of two or three planes.
    int crossed(I& cell, const V& p, const V& q) const {
        I next{int(std::floor(q[0] + .5)), int(std::floor(q[1] + .5)), int(std::floor(q[2] + .5))};
        while (next != cell) {
            V times{2, 2, 2};
            for (int d = 0; d < 3; ++d)
                if (next[d] != cell[d])
                    times[d] = (cell[d] + std::copysign(.5, q[d] - p[d]) - p[d]) / (q[d] - p[d]);
            double first = std::min({times[0], times[1], times[2]});
            for (int d = 0; d < 3; ++d)
                if (times[d] <= first) {
                    cell[d] += q[d] > p[d] ? 1 : -1;
                    if (cell[d] < 0 || cell[d] >= n[d]) return 0;
                }
            int tag = labels[id(cell)];
            if (tag) return tag;
        }
        return -1;
    }

    int trace(I cell, double h, int steps, uint32_t& used) const {
        V p{double(cell[0]), double(cell[1]), double(cell[2])};
        if (labels[id(cell)]) return labels[id(cell)];
        for (int iter = 0; iter < steps; ++iter) {
            auto a = slope(p);
            if (a == V{}) return 0;
            auto b = slope(add(p, a, h * .5));
            auto c = slope(add(p, b, h * .5));
            auto d = slope(add(p, c, h));
            V q;
            for (int k = 0; k < 3; ++k) q[k] = p[k] + (h / 6) * (a[k] + 2 * (b[k] + c[k]) + d[k]);
            ++used;
            int tag = crossed(cell, p, q);
            if (tag >= 0) return tag;
            p = q;
        }
        return 0;
    }
};

py::tuple evaluate(Array<float> x, Array<float> y, Array<float> z, Array<uint8_t> labels,
                   Array<int64_t> indices, double h, int steps) {
    if (labels.ndim() != 3 || indices.ndim() != 1 || !(h > 0 && h <= .5) || steps < 1)
        throw std::invalid_argument(
            "expected 3D volume, flat indices, h in (0, .5] and positive steps");
    Reference ref;
    for (int d = 0; d < 3; ++d) {
        ref.n[d] = int(labels.shape(d));
        if (ref.n[d] < 2 || x.ndim() != 3 || y.ndim() != 3 || z.ndim() != 3 ||
            x.shape(d) != ref.n[d] || y.shape(d) != ref.n[d] || z.shape(d) != ref.n[d])
            throw std::invalid_argument("shape mismatch");
    }
    ref.labels = labels.data();
    const auto N = labels.size(), M = indices.size();
    const int64_t* ids = indices.data();
    for (int64_t i = 0; i < M; ++i)
        if (ids[i] < 0 || ids[i] >= N) throw std::invalid_argument("index out of range");
    const float *vx = x.data(), *vy = y.data(), *vz = z.data();
    py::array_t<uint16_t> result(M);
    py::array_t<uint32_t> counts(M);
    auto* r = result.mutable_data();
    auto* work = counts.mutable_data();
    {
        py::gil_scoped_release release;
        ref.v.resize(N);
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < N; ++i) ref.v[i] = {vx[i], vy[i], vz[i]};
#pragma omp parallel for schedule(dynamic, 128)
        for (int64_t i = 0; i < M; ++i) {
            int64_t j = ids[i];
            I cell{int(j / ref.n[2] / ref.n[1]), int(j / ref.n[2] % ref.n[1]), int(j % ref.n[2])};
            work[i] = 0;
            const int a = ref.trace(cell, -h, steps, work[i]);
            const int b = ref.trace(cell, h, steps, work[i]);
            r[i] = uint16_t(a * 256 + b);
        }
    }
    return py::make_tuple(result, counts);
}

PYBIND11_MODULE(_reference, m) {
    m.def("evaluate", &evaluate);
}
