"""Map each grid point to its backward and forward streamline terminals."""

import math
import operator
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from . import _native

__all__ = ["Connections", "Series", "Tracer", "connect", "cuda_devices", "with_cuda"]
__version__ = "0.3.0"
with_cuda = _native.with_cuda


def cuda_devices():
    """Return the number of visible CUDA devices supported by this build."""
    return _native.cuda_devices()


def _number(value, name, low, high):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    number = operator.index(value)
    if not low <= number <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return number


def _components(field):
    if isinstance(field, np.ndarray):
        if field.ndim not in (3, 4) or field.shape[-1] != field.ndim - 1:
            raise ValueError("a stacked field must have shape (nx, ny, 2) or (nx, ny, nz, 3)")
        field = np.moveaxis(field, -1, 0)
    arrays = tuple(np.asarray(v) for v in field)
    if len(arrays) not in (2, 3) or arrays[0].ndim != len(arrays):
        raise ValueError("expected two 2D or three 3D field components")
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("all field components must have the same shape")
    if any(a.dtype.kind not in "iuf" for a in arrays):
        raise TypeError("field components must be real numbers")
    if min(arrays[0].shape) < 2 or max(arrays[0].shape) > 2**22:
        raise ValueError("each dimension must contain between 2 and 4194304 samples")
    return arrays


def _real_array(values, name):
    a = np.asarray(values)
    if a.dtype.kind not in "fiu":
        raise TypeError(f"{name} must contain real numbers")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return np.asarray(a, dtype=np.float64)


def _real(value, name):
    a = _real_array(value, name)
    if a.ndim != 0:
        raise TypeError(f"{name} must be a scalar")
    return float(a)


def _metric(shape, spacing, axes):
    if axes is not None:
        if spacing is not None:
            raise ValueError("choose either axes or spacing")
        if len(axes) != len(shape):
            raise ValueError("expected a coordinate vector per axis")
        steps = []
        for n, axis in zip(shape, axes):
            axis = _real_array(axis, "axes")
            if axis.shape != (n,):
                raise ValueError("wrong axis shape")
            diff = np.diff(axis)
            if not (np.all(diff > 0) or np.all(diff < 0)):
                raise ValueError("axes must be strictly monotone")
            steps.append(np.gradient(axis))
    else:
        if spacing is None:
            spacing = 1.0
        distances = np.broadcast_to(_real_array(spacing, "spacing"), (len(shape),))
        steps = [np.full(n, s) for n, s in zip(shape, distances)]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        metric = tuple(np.ascontiguousarray(1.0 / step, dtype=np.float32) for step in steps)
    if any(not np.all(np.isfinite(m)) or np.any(m == 0) for m in metric):
        raise ValueError("inverse grid spacings must be finite and nonzero in float32")
    return metric


def _layout(a, reverse, dtype, threads=0):
    values = a.T if reverse else a
    if (
        dtype is np.uint8
        and values.dtype == np.uint8
        and values.flags.f_contiguous
        and not values.flags.c_contiguous
        and values.size >= 65536
    ):
        return _native.transpose_bytes(values.T, threads)
    return np.require(values, dtype=dtype, requirements=["C", "A"])


def _mask(values, shape, reverse, threads):
    if values is None:
        return None
    values = np.asarray(values)
    if values.shape != shape:
        raise ValueError("mask must match the grid shape")
    if values.dtype.kind not in "bui":
        raise TypeError("mask must be an integer or boolean array")
    if values.dtype not in (np.uint8, np.bool_):
        values = values != 0
    return _layout(values.view(np.uint8), reverse, np.uint8, threads)


# Initial stride, step length and stencil.
_MODES = {
    "fast": (8, 0.75, False),
    "balanced": (8, 0.375, True),
    "refined": (8, 0.0625, True),
    "direct": (1, 0.25, True),
}


def _integration(step, default_step, max_steps):
    step = default_step if step is None else _real(step, "step")
    if not 0 < step <= 1 or np.float32(step) == 0:
        raise ValueError("step must be in (0, 1] and representable in float32")
    if max_steps is None:
        max_steps = math.ceil(4096 / step)
    return step, _number(max_steps, "max_steps", 1, 2**31 - 1)


def _probe_interval(step):
    # A shorter step should improve the integration without making the
    # solver trust nearby labels sooner along the trajectory. Check after
    # at least 12 grid units, rounded up to a power of two in steps.
    return 1 << min(30, (math.ceil(12 / step) - 1).bit_length())


def _initial_stride(shape, initial):
    # The first lattice has no previously solved neighbors. Limit the
    # growth of this expensive pass, without arbitrarily large gaps.
    if initial == 1:
        return 1
    while initial < 32 and math.prod((n - 2) // initial + 2 for n in shape) > 65536:
        initial *= 2
    return initial


@dataclass(frozen=True, eq=False)
class Connections:
    """Directed endpoint labels, packed as (backward << 8) | forward.

    The array has grid shape for connect and one entry per seed for
    connect_points. The byte views share storage with packed.
    Zero means that no region was identified. A zero is never evidence
    that a line is closed.
    integrations counts directed paths launched, before downstream reuse.
    For connect_columns this counts paths shared along the invariant axis.
    stride is the actual spacing of the starting lattice. step, max_steps
    and reuse record the solve settings. reuse is zero for independent rays.
    If refined is true, these settings describe the fine pass. The count
    includes directed integrations on both passes.
    """

    packed: np.ndarray
    integrations: int
    backend: str
    stride: int
    threads: int = 0
    step: float = 0.0
    max_steps: int = 0
    reuse: int = 0
    storage: str = "float32"
    refined: bool = False

    def _extract(self, region, edges=False, mask=None):
        if self.packed.ndim == 1:
            if edges:
                raise ValueError("boundary requires a dense connectivity map")
            if region:
                return np.uint8(self.forward == region) + (self.backward == region)
            return (self.forward != 0) & (self.backward != 0)
        reverse = self.packed.flags.f_contiguous
        selection = _mask(mask, self.packed.shape, reverse, self.threads)
        values = _layout(self.packed, reverse, np.uint16)
        answer = _native.extract(values, region, edges, selection, self.threads)
        if edges or not region:
            answer = answer.view(np.bool_)
        return answer.T if reverse else answer

    def _byte(self, high):
        offset = int(high == (sys.byteorder == "little"))
        if self.packed.ndim == 1:
            return self.packed.view(np.uint8)[offset::2]
        storage = self.packed if self.packed.flags.c_contiguous else self.packed.T
        return np.ndarray(
            self.packed.shape,
            dtype=np.uint8,
            buffer=storage,
            offset=offset,
            strides=self.packed.strides,
        )

    @property
    def backward(self):
        """First region encountered in the direction opposite the field."""
        return self._byte(True)

    @property
    def forward(self):
        """First region encountered in the direction of the field."""
        return self._byte(False)

    @property
    def resolved(self):
        """True where both endpoints are labeled."""
        return self._extract(0)

    def hits(self, region):
        """Count endpoints in region. Use resolved to exclude unknown endpoints."""
        label = _number(region, "region", 1, 255)
        return self._extract(label)

    def class_counts(self, region, *, previous=None, mask=None):
        """Count connectivity classes or transitions at the same seeds.

        Return four int64 counts in order of unresolved, zero, one or
        two endpoints in region. A pair with either endpoint zero is
        unresolved. If previous is another Connections for the same
        seeds, return a 4 by 4 table with the old classes in rows and
        the current classes in columns.

        The mask selects points to count. Without it all entries count,
        including terminals and skipped entries. Use the intersection
        of both seed masks when selection changes between frames.
        """
        label = _number(region, "region", 1, 255)
        reverse = self.packed.flags.f_contiguous
        selection = _mask(mask, self.packed.shape, reverse, self.threads)
        values = _layout(self.packed, reverse, np.uint16)
        old = None
        if previous is not None:
            if not isinstance(previous, Connections):
                raise TypeError("previous must be a Connections result")
            if previous.packed.shape != self.packed.shape:
                raise ValueError("previous and current results must have the same shape")
            old = _layout(previous.packed, reverse, np.uint16)
        return _native.class_counts(values, label, old, selection, self.threads)

    def boundary(self, region=None, *, mask=None):
        """Mark both sides of a change between face-sharing, resolved seeds.

        By default compare ordered endpoint pairs. With a region ID compare
        the number of hits on that region, ignoring which direction gets
        there. Use mask=(regions == 0) to exclude the terminal samples.
        """
        label = 0 if region is None else _number(region, "region", 1, 255)
        return self._extract(label, edges=True, mask=mask)


def _field_arrays(field, components, reverse):
    # A component-last C stack can be packed without three staging copies.
    if not reverse and isinstance(field, np.ndarray) and field.flags.c_contiguous:
        return [_layout(field, False, np.float32)]
    if reverse:
        components = components[::-1]
    return [
        np.require(a.T if reverse else a, dtype=np.float32, requirements=["A"]) for a in components
    ]


class _Grid:
    """Validation and solve options shared by fixed fields and series."""

    def _configure(self, regions, spacing, axes, min_speed, backend, threads, device, storage):
        labels = np.asarray(regions)
        if labels.shape != self.shape:
            raise ValueError("regions must match the field shape")
        if labels.dtype.kind not in "bui":
            raise TypeError("regions must be an integer or boolean array")
        if labels.dtype not in (np.uint8, np.bool_) and (labels.min() < 0 or labels.max() > 255):
            raise ValueError("region labels must be in 0..255")
        if backend == "auto":
            backend = "cuda" if cuda_devices() else "cpu"
        if backend not in ("cpu", "cuda"):
            raise ValueError("backend must be 'cpu', 'cuda' or 'auto'")
        if storage not in ("float32", "float16"):
            raise ValueError("storage must be 'float32' or 'float16'")
        if storage == "float16" and backend != "cuda":
            raise ValueError("float16 storage requires CUDA")
        self.storage = storage
        min_speed = _real(min_speed, "min_speed")
        if not 0 <= min_speed <= np.finfo(np.float32).max:
            raise ValueError("min_speed must be nonnegative and fit in float32")
        threads = _number(threads, "threads", 0, 1024)
        device = _number(device, "device", 0, 2**31 - 1)
        if backend == "cuda" and device >= cuda_devices():
            raise RuntimeError(
                "CUDA device unavailable. Check the CUDA build, driver and device index."
            )
        self.backend = backend
        self.threads = threads
        metric = _metric(self.shape, spacing, axes)
        settings = min_speed, threads, device if backend == "cuda" else -1, storage == "float16"
        return labels, metric, settings

    def _options(
        self,
        *,
        mask=None,
        outside=0,
        mode="balanced",
        stride=None,
        step=None,
        max_steps=None,
        reuse=None,
    ):
        if mode not in _MODES:
            raise ValueError("mode must be 'fast', 'balanced', 'refined' or 'direct'")
        initial, default_step, wide = _MODES[mode]
        stride = (
            _initial_stride(self.shape, initial)
            if stride is None
            else _number(stride, "stride", 1, 2**22)
        )
        step, max_steps = _integration(step, default_step, max_steps)
        if reuse is None:
            reuse = 0 if stride == 1 else _probe_interval(step)
        else:
            reuse = _number(reuse, "reuse", 0, 2**30)
        if mode == "refined" and step > 0.25:
            raise ValueError("refined mode needs a step at most 0.25")
        if mode == "direct" and (stride != 1 or reuse != 0):
            raise ValueError("direct mode requires stride=1 and reuse=0")
        outside = _number(outside, "outside", 0, 255)
        mask = _mask(mask, self.shape, self._reverse, self.threads)
        return stride, step, max_steps, reuse, wide, outside, mode == "refined", mask

    def _result(self, result, options):
        pairs, count, actual_stride = result
        _, step, max_steps, reuse, _, _, refined, _ = options
        return Connections(
            pairs.T if self._reverse else pairs,
            count,
            self.backend,
            actual_stride,
            threads=self.threads,
            step=step,
            max_steps=max_steps,
            reuse=reuse if actual_stride > 1 else 0,
            refined=refined,
            storage=self.storage,
        )


class Tracer(_Grid):
    """Snapshot an immutable grid and its terminal regions for repeated solves.

    Supply a sequence of arrays in NumPy axis order or a single array with a
    trailing component axis. Regions are integers 0..255. Positive labels stop
    a ray on entry into the voxel centered at that grid sample.

    spacing is a scalar or one signed spacing per axis. For stretched grids
    pass axes, a sequence of strictly monotone vectors of sample coordinates.
    Velocities are transformed to index units using the nodal inverse spacing.
    min_speed is a threshold in those units. threads sets the OpenMP team
    size (0 follows the OpenMP environment). It also applies to packing
    strided host inputs for CUDA and map helpers for either backend.
    CUDA devices are zero-based. On CUDA, storage="float16" uses a globally
    scaled half-precision field to save memory. Integration uses float32.
    Float16 quantization can change the terminal reached by a long path.
    """

    def __init__(
        self,
        field,
        regions,
        *,
        spacing=None,
        axes=None,
        min_speed=0.0,
        backend="auto",
        threads=0,
        device=0,
        storage="float32",
    ):
        components = _components(field)
        self.shape = components[0].shape
        labels, metric, settings = self._configure(
            regions, spacing, axes, min_speed, backend, threads, device, storage
        )
        # Process Fortran-layout inputs in their native storage order.
        self._reverse = all(a.flags.f_contiguous for a in components)
        arrays = _field_arrays(field, components, self._reverse)
        if self._reverse:
            metric = metric[::-1]
        tags = _layout(labels, self._reverse, np.uint8, self.threads)
        self._tracer = _native.Tracer(arrays, metric, tags, *settings)

    @property
    def max_stride(self):
        """Largest initial lattice spacing that includes each terminal ID."""
        return self._tracer.max_stride

    def release_workspace(self):
        """Free cached CUDA result, mask and parent arrays, retaining the field.

        This waits for any current solve on this CUDA tracer. Later dense
        calls allocate what they need again. Previous NumPy results remain
        valid. CPU solves already release their work arrays after each call.
        """
        self._tracer.release_workspace()

    def connect_columns(self, axis, *, mask=None, outside=0, step=None, max_steps=None):
        """Trace a 3D field invariant along one grid axis.

        Every stored index velocity along each column must be the same.
        This is checked on every call. The terminal geometry and mask
        may vary freely. Axis numbering follows the original NumPy arrays.
        Step length and budget follow direct mode. The result covers the
        grid and integrations counts directed column trajectories.
        """
        if len(self.shape) != 3:
            raise ValueError("connect_columns requires a 3D field")
        axis = _number(axis, "axis", -3, 2) % 3
        step, max_steps = _integration(step, _MODES["direct"][1], max_steps)
        outside = _number(outside, "outside", 0, 255)
        mask = _mask(mask, self.shape, self._reverse, self.threads)
        pairs, count, stride = self._tracer.connect(
            1, step, max_steps, 0, True, outside, False, mask, axis if self._reverse else 2 - axis
        )
        return Connections(
            pairs.T if self._reverse else pairs,
            count,
            self.backend,
            1,
            threads=self.threads,
            step=step,
            max_steps=max_steps,
            storage=self.storage,
        )

    def connect_points(self, seeds, *, outside=0, step=None, max_steps=None, mode="direct"):
        """Trace an (n, ndim) integer array of seed coordinates independently.

        Each row lists one grid point in the input array's axis order.
        The returned Connections has length n, including repeated points
        in their original order. No full-size output or seed mask is needed.
        Choose "direct" for ordinary midpoint integration (step 0.25)
        or "refined" for corrected midpoint integration (step 1/16).
        Both trace each direction independently, without an initial
        survey or downstream probes. Boundary extraction needs a dense map.
        """
        seeds = np.asarray(seeds)
        if seeds.ndim != 2 or seeds.shape[1] != len(self.shape):
            raise ValueError("expected a seed array of shape (n, ndim)")
        if seeds.dtype.kind not in "iu":
            raise TypeError("seed coordinates must be integers")
        order = "F" if self._reverse else "C"
        indices = np.ravel_multi_index(tuple(seeds.T), self.shape, order=order)
        if mode not in ("direct", "refined"):
            raise ValueError("point mode must be 'direct' or 'refined'")
        step, max_steps = _integration(step, _MODES[mode][1], max_steps)
        if mode == "refined" and step > 0.25:
            raise ValueError("refined mode needs a step at most 0.25")
        outside = _number(outside, "outside", 0, 255)
        pairs, count = self._tracer.connect_points(
            indices.view(np.uintp), step, max_steps, outside, mode == "refined"
        )
        return Connections(
            pairs,
            count,
            self.backend,
            1,
            threads=self.threads,
            step=step,
            max_steps=max_steps,
            storage=self.storage,
            refined=mode == "refined",
        )

    def connect(
        self,
        *,
        mask=None,
        outside=0,
        mode="balanced",
        stride=None,
        step=None,
        max_steps=None,
        reuse=None,
    ):
        """Return both endpoint labels for each selected grid point.

        mode selects numerical defaults. "fast" checks only the bracketing
        parents on the finest levels. "balanced" also checks adjacent
        parents at every level and uses shorter steps. "direct" integrates
        each direction independently.

        "refined" first solves in balanced mode at step 0.75, reuse=0.
        It keeps a direction only if every initial label within two
        grid samples along each axis agrees on a positive destination.
        It traces the remaining directions with a corrected midpoint
        rule and a smaller step (1/16 by default, at most 0.25).
        This helps where nearby paths separate. A small
        feature missed in the first pass can still be missed in both.

        stride is the initial lattice spacing, a power of two. Hierarchical
        defaults are 8, 16 or 32 depending on volume size. The effective value
        is capped at max_stride and reported on the result. Set stride=1
        to disable all label sharing. In hierarchical modes, reuse sets the
        number of integration steps between checks for agreement downstream
        (a power of two, or 0 to disable this additional shortcut). The
        default rounds 12 / step up to a power of two, capped at 2**30.
        In refined mode the interval applies only to the fine pass,
        which requires two consecutive matching positive votes for
        early termination. At stride=1 only independent fine paths run.

        step is the integration length in index units, in (0, 1]. max_steps
        is the per-ray budget, defaulting to ceil(4096 / step). An inferred
        label may describe a path longer than this integration budget.
        In refined mode the preliminary pass uses the same nominal
        length rounded up to a whole step of 0.75.

        outside is the label for leaving the grid. A false mask entry skips
        only that seed and has no effect on the field or terminal voxels.
        """
        options = self._options(
            mask=mask,
            outside=outside,
            mode=mode,
            stride=stride,
            step=step,
            max_steps=max_steps,
            reuse=reuse,
        )
        return self._result(self._tracer.connect(*options, -1), options)


class Series(_Grid):
    """Trace successive fields on a fixed grid with fixed terminal regions.

    Construct once per geometry. The coordinates and regions are captured
    here. The first field determines the internal storage order. Later fields
    can have different strides or layout. Each solve uses only that frame's
    velocities, and each result owns independent storage.

    Use connect for a single field or map for an iterable. Changing the mesh
    or terminal labels requires a new Series. Calls on one series must not
    overlap. Independent series can be used from different threads.
    """

    def __init__(
        self,
        regions,
        *,
        spacing=None,
        axes=None,
        min_speed=0.0,
        backend="auto",
        threads=0,
        device=0,
        storage="float32",
    ):
        regions = np.asarray(regions)
        self.shape = regions.shape
        if regions.ndim not in (2, 3):
            raise ValueError("regions must be a 2D or 3D grid")
        if min(self.shape) < 2 or max(self.shape) > 2**22:
            raise ValueError("each dimension must contain between 2 and 4194304 samples")
        labels, self._metric, self._settings = self._configure(
            regions, spacing, axes, min_speed, backend, threads, device, storage
        )
        self._labels = np.array(labels, order="K", dtype=np.uint8, copy=True)
        self._tracer = None
        self._lock = threading.Lock()

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("frame series is already in use")
        try:
            yield
        finally:
            self._lock.release()

    def reset(self):
        """Release field and work buffers. Keep the original grid and regions."""
        with self._exclusive():
            self._tracer = None

    def _new_tracer(self):
        metric = self._metric[::-1] if self._reverse else self._metric
        tags = _layout(self._labels, self._reverse, np.uint8, self.threads)
        self._labels = tags.T if self._reverse else tags
        return _native.Series(metric, tags, *self._settings)

    def _prepare(self, field, target=None):
        components = _components(field)
        if components[0].shape != self.shape:
            raise ValueError("field must match the series grid shape")
        if self._tracer is None:
            self._reverse = all(a.flags.f_contiguous for a in components)
            self._tracer = self._new_tracer()
        if target is None:
            target = self._tracer
        target.prepare(_field_arrays(field, components, self._reverse))

    def _solve(self, options):
        return self._result(self._tracer.connect(*options), options)

    def connect(self, field, **options):
        """Trace one new field. Accepts the same keywords as Tracer.connect."""
        with self._exclusive():
            self._prepare(field)
            return self._solve(self._options(**options))

    def map(self, fields, *, prefetch="read", **options):
        """Yield one Connections per input field in order.

        "read" reads one field ahead on the caller's thread while a worker
        traces the current snapshot. "prepare" also packs or uploads the
        next field and starts tracing it before yielding a result. It needs
        room for two snapshots. Early close waits for the in-flight solve.
        "none" reads only on demand. The producer may reuse its buffers. Other keywords
        are the same as for Tracer.connect. A prefetching iterator owns
        the series until exhausted or closed.
        """
        if prefetch == "none":
            for field in fields:
                yield self.connect(field, **options)
            return
        if prefetch not in ("read", "prepare"):
            raise ValueError("prefetch must be 'none', 'read' or 'prepare'")

        from concurrent.futures import ThreadPoolExecutor

        # Reject a concurrent call before asking its reader for any input.
        with self._exclusive(), ThreadPoolExecutor(max_workers=1) as pool:
            it = iter(fields)
            end = object()
            field = next(it, end)
            if field is end:
                return
            self._prepare(field)
            del field
            args = self._options(**options)
            if args[-1] is not None:
                # The reader can write host arrays while the worker runs.
                args = (*args[:-1], args[-1].copy())
            spare = None
            future = pool.submit(self._solve, args)
            while True:
                try:
                    field = next(it, end)
                    if field is not end and prefetch == "prepare":
                        if spare is None:
                            spare = self._new_tracer()
                        self._prepare(field, spare)
                        field = None
                except Exception:
                    # Deliver a successful frame before a later reader or
                    # upload failure. An earlier solve failure takes priority.
                    yield future.result()
                    raise
                if field is end:
                    yield future.result()
                    return
                if prefetch == "prepare":
                    # Wait before swapping snapshots. Launch the next
                    # solve while the caller consumes the current map.
                    result = future.result()
                    self._tracer, spare = spare, self._tracer
                    future = pool.submit(self._solve, args)
                    yield result
                    del result
                else:
                    yield future.result()
                    del future
                    self._prepare(field)
                    del field
                    future = pool.submit(self._solve, args)


def connect(
    field,
    regions,
    *,
    spacing=None,
    axes=None,
    mask=None,
    outside=0,
    mode="balanced",
    stride=None,
    step=None,
    max_steps=None,
    reuse=None,
    min_speed=0.0,
    backend="auto",
    threads=0,
    device=0,
    storage="float32",
):
    """Trace both ways from a grid. See Tracer and Tracer.connect for options."""
    tracer = Tracer(
        field,
        regions,
        spacing=spacing,
        axes=axes,
        min_speed=min_speed,
        backend=backend,
        threads=threads,
        device=device,
        storage=storage,
    )
    return tracer.connect(
        mask=mask,
        outside=outside,
        mode=mode,
        stride=stride,
        step=step,
        max_steps=max_steps,
        reuse=reuse,
    )
