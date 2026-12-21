# Streamreach Python API

Use `sr.connect` for a single map, `sr.Tracer` for several queries on a
fixed field, and `sr.Series` for successive fields on one grid. All
three accept NumPy arrays, including in a CUDA build. They return
`Connections` objects with NumPy arrays on the host.

## One field

~~~text
sr.connect(field, regions, *, spacing=None, axes=None, mask=None,
           outside=0, mode="balanced", stride=None, step=None,
           max_steps=None, reuse=None, min_speed=0.0, backend="auto",
           threads=0, device=0, storage="float32")

sr.Tracer(field, regions, *, spacing=None, axes=None, min_speed=0.0,
          backend="auto", threads=0, device=0, storage="float32")

tracer.connect(*, mask=None, outside=0, mode="balanced", stride=None,
               step=None, max_steps=None, reuse=None)
~~~

`sr.connect` builds a tracer and calls `tracer.connect` once. A tracer
takes a snapshot of the field and terminal IDs. Construct a new tracer
when those inputs change. Leave input arrays unchanged while a call is
in progress.

This example uses a stretched x axis, decreasing z and a channel with
two outlets. The field has no y or z component.

~~~python
import numpy as np
import streamreach as sr

x = np.sinh(np.linspace(-1, 1, 65))
y = np.linspace(-1, 1, 33)
z = np.linspace(1, -1, 17)
regions = np.zeros((x.size, y.size, z.size), dtype=np.uint8)
regions[0] = 1
regions[-1, :16] = 2
regions[-1, 16:] = 3

u = np.ones(regions.shape, dtype=np.float32)
zero = np.zeros_like(u)
field = (u, zero, zero)
tracer = sr.Tracer(field, regions, axes=(x, y, z))
result = tracer.connect()
print(result.class_counts(2, mask=regions == 0))
~~~

### Grid and terminal IDs

* Supply two 2D or three 3D real component arrays with identical
  shapes. Alternatively, pass one array of shape `(nx, ny, 2)` or
  `(nx, ny, nz, 3)`. Each spatial dimension must contain 2 to 2²² samples.
  Use `np.broadcast_to` for a component defined by a smaller profile.
* Component order follows the **logical array axes**. For data indexed
  by `[z, y, x]`, pass `(bz, by, bx)` with `axes=(z, y, x)`. Keep the
  same logical order for C and Fortran layouts. Interpolate staggered
  components to common sample positions before tracing.
* Give `spacing` as one signed nonzero value or one per axis. It defaults
  to one. For stretched grids, use `axes` instead, with one finite,
  strictly increasing or decreasing coordinate vector per axis. Inverse
  spacings must be finite and nonzero in float32.
* Supply physical components with physical spacing. If components are
  already in grid units, omit both metric options. `min_speed` is a
  nonnegative threshold **after** conversion to grid units.
* `regions` is a Boolean or integer array with the spatial shape of the
  field. Zero is free space. IDs 1 to 255 stop a path when it enters the
  voxel centered on that sample. Multiple regions can share an ID.
  With a Boolean array all terminals have ID 1.

### Execution

| Keyword | Meaning |
| --- | --- |
| `backend` | `"auto"` selects CUDA when visible to this build, otherwise CPU. Request `"cpu"` or `"cuda"` explicitly to fix the backend. |
| `threads` | CPU worker count, including host preparation and map operations. Zero follows the OpenMP environment. |
| `device` | Zero-based CUDA index among visible devices. |
| `storage` | `"float32"` by default. CUDA also accepts `"float16"` for the field snapshot. Integration still uses float32. |

`sr.with_cuda` reports build support. `sr.cuda_devices()` counts visible
devices. Automatic selection does not check whether the field fits.
`tracer.release_workspace()` frees cached CUDA work arrays while keeping
the snapshot and returned results. CPU work arrays are temporary.
See `docs/algorithm.md` for memory estimates and precision limits.

## Select seeds and set the tracing rules

`mask` selects starting points. Supply a Boolean or integer array with
the shape of `regions`. Nonzero entries are selected. Skipped points
remain part of the field and can still be terminals. The dense result
has a zero pair at each skipped point.

~~~python
section = np.zeros(regions.shape, dtype=bool)
section[:, :, z.size // 2] = True
cut = tracer.connect(mask=section, mode="direct", step=0.125)
print(cut.forward[:, :, z.size // 2])
~~~

`outside` is the ID assigned when a path crosses an exterior face.
The default zero leaves such exits unknown. Give a positive ID up to
255 to label all exits together. To distinguish faces, assign distinct
IDs to the outer samples in `regions`.

| `mode` | Default step | How destinations are found |
| --- | ---: | --- |
| `"fast"` | 0.75 | Share agreeing labels using a narrower neighborhood on the two finest levels. |
| `"balanced"` | 0.375 | Use wider neighborhoods on every level. This is the default. |
| `"refined"` | 0.0625 | Retain agreeing positive survey labels and retrace other directions with a corrected midpoint rule. |
| `"direct"` | 0.25 | Trace both directions independently for every selected active seed. |

* `step` is a positive length in grid-index units, at most 1
  (0.25 in refined mode). In refined mode it controls the fine pass.
* `max_steps` limits each integrated direction. The default is
  `ceil(4096 / step)`. A shared endpoint can represent a longer path.
  Use independent tracing to enforce a budget at each seed.
* `stride` sets the initial seed spacing to a power of two up to 2²².
  Hierarchical modes request 8, 16 or 32 depending on grid size.
  `tracer.max_stride` limits this to preserve terminal ID coverage.
  Set `stride=1` to disable all label sharing, including the survey
  in refined mode.
* `reuse` is the number of integration steps between checks for
  downstream labels. Choose a power of two up to 2³⁰. By default the
  interval rounds `12 / step` up to a power of two, capped at 2³⁰.
  `reuse=0` disables downstream checks. Neighboring starts can still
  share labels when `stride > 1`. Direct mode requires `stride=1` and
  `reuse=0`, which it selects automatically.

See `docs/validation.md` for ways to check inferred labels.

## Query a point list or an invariant axis

~~~text
tracer.connect_points(seeds, *, outside=0, step=None, max_steps=None,
                      mode="direct")
tracer.connect_columns(axis, *, mask=None, outside=0, step=None,
                       max_steps=None)
~~~

`connect_points` takes an integer array of shape `(count, ndim)`.
Each row contains zero-based grid indices in input axis order. Both
`"direct"` and `"refined"` integrate independently, with their usual
step defaults. The one-dimensional output preserves order and duplicates.

~~~python
seeds = np.array([[32, 4, 8], [32, 28, 8]])
sample = tracer.connect_points(seeds, mode="refined")
print(sample.backward, sample.forward)
print(result.packed[tuple(seeds.T)] != sample.packed)
~~~

`connect_columns` is for a 3D field invariant along one axis. It verifies
that all stored velocity components in grid units are identical along
that axis. Terminal IDs and seed selections may vary along it. The
velocity component parallel to the axis can be nonzero. The method
returns a dense map and uses the direct step and budget defaults.

~~~python
columns = tracer.connect_columns(axis=2)
print(columns.forward[32, 4, :])
~~~

Signed NumPy axis indices are accepted. A mismatch raises `ValueError`.
Nonuniform spacing can break invariance in grid units. Reduced storage
precision can hide small differences, so use this method only for a
known symmetry.

## Read a Connections result

| Property or call | Meaning |
| --- | --- |
| `packed` | uint16 array, one pair per seed. The high byte is backward and the low byte is forward. |
| `backward`, `forward` | uint8 views into `packed`, against and along the field respectively. |
| `resolved` | Boolean array indicating that both labels are positive. |
| `hits(region)` | Number of endpoints equal to a given positive ID, including hits in partially resolved pairs. |
| `boundary(region=None, *, mask=None)` | Dense maps only. Marks both sides of changes between selected, resolved, face-sharing neighbors. Compares ordered pairs by default or hit counts for a supplied ID. |
| `class_counts(region, *, previous=None, mask=None)` | Four int64 counts in order of unresolved, then resolved with zero, one or two hits. With an earlier result, returns a 4 × 4 transition table. |
| `backend`, `threads`, `storage` | Execution settings used for this map. |
| `stride`, `step`, `max_steps`, `reuse` | Effective lattice spacing and integration settings. Independent paths report zero reuse. |
| `refined`, `integrations` | Whether the corrected rule is enabled and how many directed paths started. Includes both passes in refined mode. Column solves count shared trajectories. |

Selected terminals have their own ID in both directions. An unknown
endpoint can indicate stagnation, a step limit or an unlabeled exit.
Use `mask=regions == 0` when counting only free seeds, intersected with
any seed selection. For repeated fields and transition tables see
`docs/series.md`.

## Moving from pyfefi2

For `LineTracer3.find_open_close(ends_flags, trace_flags)`, pass
`ends_flags` as `regions` and `trace_flags` as `mask`. The corresponding
array is `result.packed`. Skipped seeds have value zero. A value of
`0xffff` means two hits on region 255. The full volume is selectable,
including the outer layers. Review terminal placement and the stopping
conventions in `docs/algorithm.md` before comparing physical classes.
