#include "streamreach/engine.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using namespace streamreach;

namespace {
template <class T> using Array = py::array_t<T, py::array::c_style>;
using FieldArray = py::array_t<float, 0>;

py::array_t<uint8_t> transpose_map(Array<uint8_t> input, int threads) {
    int dim = int(input.ndim());
    if (dim != 2 && dim != 3) throw std::invalid_argument("expected a 2D or 3D byte map");
    if (threads < 0 || threads > 1024) throw std::invalid_argument("invalid thread count");
    std::vector<py::ssize_t> shape(input.shape(), input.shape() + dim);
    for (auto n : shape)
        if (n < 2 || n > (1 << 22)) throw std::invalid_argument("invalid byte map shape");
    Grid grid{int(shape.back()), dim == 3 ? int(shape[1]) : 1, int(shape.front())};
    std::reverse(shape.begin(), shape.end());
    py::array_t<uint8_t> output(shape);
    const auto* src = input.data();
    auto* dst = output.mutable_data();
    {
        py::gil_scoped_release release;
        transpose_bytes(grid, src, dst, threads);
    }
    return output;
}

py::array_t<uint8_t> extract_map(Array<uint16_t> pairs, uint8_t region, bool edges, py::object mask,
                                 int threads) {
    int dim = int(pairs.ndim());
    std::vector<py::ssize_t> shape(pairs.shape(), pairs.shape() + dim);
    if (dim != 2 && dim != 3) throw std::invalid_argument("expected a 2D or 3D pair map");
    for (auto n : shape)
        if (n < 2 || n > (1 << 22)) throw std::invalid_argument("invalid pair map shape");
    if (threads < 0 || threads > 1024) throw std::invalid_argument("invalid thread count");
    Grid grid{int(shape[dim - 1]), int(shape[dim - 2]), dim == 3 ? int(shape[0]) : 1};
    Array<uint8_t> selection;
    const uint8_t* valid = nullptr;
    if (!mask.is_none()) {
        selection = mask.cast<Array<uint8_t>>();
        if (selection.ndim() != dim || !std::equal(shape.begin(), shape.end(), selection.shape()))
            throw std::invalid_argument("mask must match the grid shape");
        valid = selection.data();
    }
    py::array_t<uint8_t> result(shape);
    const auto* src = pairs.data();
    auto* dst = result.mutable_data();
    {
        py::gil_scoped_release release;
        extract(grid, src, region, edges, valid, dst, threads);
    }
    return result;
}

py::array_t<int64_t> count_map(Array<uint16_t> pairs, uint8_t region, py::object previous,
                               py::object mask, int threads) {
    if (!region) throw std::invalid_argument("expected a positive region");
    if (threads < 0 || threads > 1024) throw std::invalid_argument("invalid thread count");
    auto check = [&](const py::array& a) {
        if (pairs.ndim() != a.ndim() ||
            !std::equal(pairs.shape(), pairs.shape() + pairs.ndim(), a.shape()))
            throw std::invalid_argument("array shapes must agree");
    };
    std::vector<py::ssize_t> shape{4};
    Array<uint16_t> last;
    Array<uint8_t> selection;
    if (!previous.is_none()) {
        last = previous.cast<Array<uint16_t>>();
        check(last);
        shape.push_back(4);
    }
    if (!mask.is_none()) {
        selection = mask.cast<Array<uint8_t>>();
        check(selection);
    }
    py::array_t<int64_t> result(shape);
    const auto* old = previous.is_none() ? nullptr : last.data();
    const auto* valid = mask.is_none() ? nullptr : selection.data();
    auto n = size_t(pairs.size());
    auto* dst = result.mutable_data();
    const auto* src = pairs.data();
    if (n) {
        py::gil_scoped_release release;
        class_counts(n, src, old, valid, region, dst, threads);
    } else {
        std::fill_n(dst, result.size(), int64_t(0));
    }
    return result;
}

class Tracer {
    std::vector<py::ssize_t> shape;

protected:
    std::unique_ptr<Engine> engine;

    void check(const py::array& a) const {
        if (a.ndim() != py::ssize_t(shape.size()) ||
            !std::equal(shape.begin(), shape.end(), a.shape()))
            throw std::invalid_argument("array shapes must agree");
    }

    explicit Tracer(const Array<uint8_t>& labels)
        : shape(labels.shape(), labels.shape() + labels.ndim()) {}

    void load(const std::vector<FieldArray>& fields, const std::vector<Array<float>>& metric,
              const Array<uint8_t>& labels, float min_speed, int threads, int device,
              bool half_storage, bool reusable) {
        check(labels);
        const int dim = int(shape.size());
        const bool stacked = fields.size() == 1;
        if ((dim != 2 && dim != 3) || (!stacked && int(fields.size()) != dim) ||
            int(metric.size()) != dim)
            throw std::invalid_argument("expected one component and one metric per grid axis");
        if (stacked) {
            const auto& f = fields.front();
            if (f.ndim() != dim + 1 || f.shape(dim) != dim ||
                !std::equal(shape.begin(), shape.end(), f.shape()))
                throw std::invalid_argument("invalid stacked field shape");
        }
        for (auto n : shape)
            if (n < 2 || n > (1 << 22))
                throw std::invalid_argument("each dimension must have 2 to 4194304 nodes");
        if (!(min_speed >= 0) || !std::isfinite(min_speed) || threads < 0 || threads > 1024)
            throw std::invalid_argument("invalid threshold or thread count");
        Input input{};
        input.grid = {int(shape[dim - 1]), int(shape[dim - 2]), dim == 3 ? int(shape[0]) : 1};
        input.regions = labels.data();
        input.min_speed = min_speed;
        input.interleaved = stacked;
        input.reusable = reusable;
        for (int d = 0; d < dim; ++d) {
            const auto& a = fields[stacked ? 0 : d];
            if (!stacked) check(a);
            if (stacked && !(a.flags() & py::array::c_style))
                throw std::invalid_argument("expected a contiguous stack");
            if (metric[d].ndim() != 1 || metric[d].size() != shape[d])
                throw std::invalid_argument("wrong axis length");
            if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(float))
                throw std::invalid_argument("field data must be aligned");
            int component = dim - d - 1;
            input.velocity[component] = a.data() + (stacked ? d : 0);
            input.metric[component] = metric[d].data();
            for (int k = 0; k < dim; ++k) {
                constexpr py::ssize_t unit = sizeof(float);
                if (a.strides(k) % unit)
                    throw std::invalid_argument("field strides must be whole float elements");
                input.strides[component][dim - k - 1] = a.strides(k) / unit;
            }
        }
        py::gil_scoped_release release;
        if (engine) {
            engine->update(input, threads);
        } else if (device < 0) {
            if (half_storage) throw std::invalid_argument("float16 storage requires CUDA");
            engine = make_cpu(input, threads);
        } else {
#ifdef STREAMREACH_WITH_CUDA
            engine = make_cuda(input, device, threads, half_storage);
#else
            throw std::runtime_error("this build has no CUDA backend");
#endif
        }
    }

public:
    Tracer(const std::vector<FieldArray>& fields, const std::vector<Array<float>>& metric,
           Array<uint8_t> labels, float min_speed, int threads, int device, bool half_storage)
        : Tracer(labels) {
        load(fields, metric, labels, min_speed, threads, device, half_storage, false);
    }

    int max_stride() const { return engine->max_stride; }

    void release_workspace() const {
        py::gil_scoped_release release;
        engine->release_workspace();
    }

    py::tuple connect_points(Array<size_t> indices, float step, int max_steps, uint8_t outside,
                             bool refined) const {
        if (refined && step > .25f)
            throw std::invalid_argument("refined mode needs a step at most 0.25");
        if (!(step > 0 && step <= 1) || max_steps < 1)
            throw std::invalid_argument("step must be in (0, 1] and max_steps must be positive");
        if (indices.ndim() != 1 ||
            reinterpret_cast<std::uintptr_t>(indices.data()) % alignof(size_t))
            throw std::invalid_argument("expected aligned, one-dimensional indices");
        size_t size = 1;
        for (auto n : shape) size *= n;
        size_t count = indices.size();
        const size_t* ids = indices.data();
        py::array_t<uint16_t> result(indices.size());
        auto* dst = result.mutable_data();
        uint64_t traces = 0;
        {
            py::gil_scoped_release release;
            for (size_t i = 0; i < count; ++i)
                if (ids[i] >= size) throw std::invalid_argument("seed index outside the grid");
            if (!outside && !engine->has_terminals)
                std::fill_n(dst, count, uint16_t(0));
            else if (count)
                traces = engine->solve_points({1, max_steps, 0, step, outside, true, refined}, ids,
                                              count, dst);
        }
        return py::make_tuple(std::move(result), traces);
    }

    py::tuple connect(int stride, float step, int max_steps, int reuse, bool wide, uint8_t outside,
                      bool refined, py::object mask, int axis) const {
        if (refined && (!wide || step > .25f || axis != -1))
            throw std::invalid_argument(
                "refined mode needs a step at most 0.25 and ordinary grid axes");
        if (stride < 1 || (stride & (stride - 1)) || stride > (1 << 22))
            throw std::invalid_argument("stride must be a positive power of two up to 4194304");
        if (!(step > 0 && step <= 1) || max_steps < 1)
            throw std::invalid_argument("step must be in (0, 1] and max_steps must be positive");
        if (reuse < 0 || (reuse & (reuse - 1)))
            throw std::invalid_argument("reuse must be zero or a positive power of two");
        if (axis != -1 && (shape.size() != 3 || axis < 0 || axis >= 3 || stride != 1 || reuse))
            throw std::invalid_argument("invalid invariant axis");
        stride = std::min(stride, max_stride());
        const uint8_t* selection = nullptr;
        Array<uint8_t> bytes;
        if (!mask.is_none()) {
            bytes = mask.cast<Array<uint8_t>>();
            check(bytes);
            selection = bytes.data();
        }
        py::array_t<uint16_t> result(shape);
        uint16_t* dst = result.mutable_data();
        size_t size = result.size();
        uint64_t traces = 0;
        {
            py::gil_scoped_release release;
            if (axis != -1)
                traces = engine->solve_columns({1, max_steps, 0, step, outside, true}, axis,
                                               selection, dst);
            else if (!outside && !engine->has_terminals)
                // No ray can yield a positive terminal.
                std::fill_n(dst, size, uint16_t(0));
            else
                traces = engine->solve({stride, max_steps, reuse, step, outside, wide, refined},
                                       selection, dst);
        }
        return py::make_tuple(std::move(result), traces, stride);
    }
};

// A series owns a single mutable snapshot. Keep it separate from the
// public, immutable tracer. A failed upload invalidates the complete
// snapshot so a later call cannot read a partially replaced field.
class Series : private Tracer {
    std::vector<Array<float>> metric;
    Array<uint8_t> labels;
    float min_speed;
    int threads, device;
    bool half_storage;
    std::mutex mutex;

    std::unique_lock<std::mutex> acquire() {
        std::unique_lock<std::mutex> lock(mutex, std::try_to_lock);
        if (!lock) throw std::runtime_error("frame series is already in use");
        return lock;
    }

public:
    Series(std::vector<Array<float>> metric, Array<uint8_t> labels, float min_speed, int threads,
           int device, bool half_storage)
        : Tracer(labels), metric(std::move(metric)), labels(std::move(labels)),
          min_speed(min_speed), threads(threads), device(device), half_storage(half_storage) {}

    void prepare(const std::vector<FieldArray>& fields) {
        auto lock = acquire();
        try {
            load(fields, metric, labels, min_speed, threads, device, half_storage, true);
        } catch (...) {
            py::gil_scoped_release release;
            engine.reset();
            throw;
        }
    }

    py::tuple connect(int stride, float step, int max_steps, int reuse, bool wide, uint8_t outside,
                      bool refined, py::object mask) {
        auto lock = acquire();
        if (!engine) throw std::runtime_error("no frame has been prepared");
        return Tracer::connect(stride, step, max_steps, reuse, wide, outside, refined, mask, -1);
    }
};
} // namespace

PYBIND11_MODULE(_native, m) {
    m.def("transpose_bytes", &transpose_map);
    m.def("extract", &extract_map);
    m.def("class_counts", &count_map);
    py::class_<Tracer>(m, "Tracer")
        .def(py::init<const std::vector<FieldArray>&, const std::vector<Array<float>>&,
                      Array<uint8_t>, float, int, int, bool>())
        .def_property_readonly("max_stride", &Tracer::max_stride)
        .def("release_workspace", &Tracer::release_workspace)
        .def("connect", &Tracer::connect)
        .def("connect_points", &Tracer::connect_points);
    py::class_<Series>(m, "Series")
        .def(py::init<std::vector<Array<float>>, Array<uint8_t>, float, int, int, bool>())
        .def("prepare", &Series::prepare)
        .def("connect", &Series::connect);
#ifdef STREAMREACH_WITH_CUDA
    m.def("cuda_devices", &cuda_devices);
    m.attr("with_cuda") = true;
#else
    m.def("cuda_devices", []() { return 0; });
    m.attr("with_cuda") = false;
#endif
}
