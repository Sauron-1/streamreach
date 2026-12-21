# How Streamreach finds connections

Each selected grid point is a seed. A path follows the field in one
direction until it enters a terminal voxel, leaves the box or can go
no farther. The two endpoint IDs suffice to describe connectivity.
Streamreach discards the path coordinates. The default solver can infer
the endpoint for one direction and integrate the other independently.

Use `docs/api.md` to choose inputs and `docs/validation.md` to check
which approximations matter for your field.

## Numerical model

The grid ranges from index zero through index `n - 1` on each axis. The
outer faces of the sampled volume are at `-0.5` and `n - 0.5`. A sample
owns the unit voxel centered on it. At half-integer coordinates the higher
index owns the point. Interpolation clamps to the first and last samples
on the two outer half cells. Supply periodic copies or choose other terminal
geometry outside the solver if periodic physics is essential. There is no
implicit wrapping.

For constant spacing, sample the index-space vector with nodal components
`u[d] = field[d] / spacing[d]`. When coordinates are supplied, estimate the
local spacing at each node with the centered difference of the coordinate
array, using one-sided differences at the ends. Interpolate this transformed
vector bilinearly or trilinearly, then follow `+u/|u|` or `-u/|u|`.
The step therefore describes index-space arc length. This nodal metric is
an approximation on stretched meshes. It is most appropriate for smoothly
varying spacings. Curvilinear coordinates and staggered vector components
require conversion to a common rectilinear grid before use.

The default snapshot uses float32. The squared speed must be finite, normal
and above the squared threshold for a step to proceed. Invalid or overflowing
nodal vectors are replaced with zero before interpolation. Below-threshold
finite samples retain their values for interpolating adjacent points. For
very large or very small physical units, rescale the whole field and the
speed threshold consistently. A uniform positive rescaling preserves
streamline geometry, while per-node rescaling can change interpolation.

### Integration and termination

For the first step, predict the midpoint from the seed tangent. At an
ordinary step evaluate the normalized tangent at the predicted midpoint
and use its signed step vector `d[k]` to advance the position. Predict the
next midpoint from the two most recent signed increments.

~~~text
q          = p + d[k]
next_mid   = q + (7/8) d[k] - (3/8) d[k-1]
~~~

The coefficients integrate a line fitted to the last two midpoint tangents,
at times −½ and −1½ relative to q, over the next half step. This takes one
new field sample per ordinary step. A compensated position sum limits phase
drift when many small increments accumulate at large grid coordinates.
Failed or strongly displaced predictions restart with an explicit midpoint
step. If the tangent cannot be evaluated, the affected endpoint is unknown
unless a terminal is reached on the checked segment. If both the region
grid and the exterior have no positive label, the result is known in
advance. No integrations are needed for an all-zero answer.

The algorithm walks crossed voxel faces along the numerical chord in order.
It checks the first entered labeled voxel or domain exit. Simultaneous
crossings enter the diagonal neighbor, skipping cells touched only at
their corners. Trajectories grazing edges and corners can change labels
with rounding or step size.

To avoid walking voxels deep in free space, a fourth field channel marks
the one-voxel neighborhood of any terminal and all domain faces. A zero
interpolant allows the chord test to be skipped. In exact arithmetic both
ends of an accepted chord are within 1.25 index units of the sample along
each axis. A crossed voxel center is then at most 1.75 units away. A marked
node has positive interpolation weight in this case. This guard applies to
the integrated chord. It cannot detect a connection missed by label sharing.

### Corrected midpoint integration

The fine paths in `mode="refined"` estimate the variation of the tangent
from one additional signed increment. Let `D[k] = d[k] - d[k-1]` and
`E[k] = D[k] - D[k-1]`. Initialize the previous increment from the seed
tangent and its first difference to zero. In exact arithmetic the update
would be

~~~text
q          = p + d[k] + w E[k]
next_mid   = q + (7/8) d[k] - (3/8) d[k-1] + (1/3) E[k]
~~~

The last term in the prediction integrates the quadratic through the
last three midpoint tangents over the next half step. In a smooth field
the midpoint rule misses approximately `E[k]/24` over a step. That
approximation can break down when a path crosses an integer grid plane.
The interpolated vector is continuous there, but its derivative can jump.

For a single slope change at fraction a between two successive midpoint
samples, a continuous piecewise linear tangent contributes its slope
change to two successive second differences with proportions `1-a` and
`a`. Integrating the linear pieces gives the combined missing area
`(a-0.5)²/2` times the slope change in step units. The code estimates
this coefficient from a nearby crossing. It estimates the preceding
midpoint as `p - d[k-1]/2 - D[k-1]/8`. For each axis compare the distance
from there to the nearby integer plane with the magnitude of the previous
increment. If any gap between that magnitude and the distance is positive,
take the largest gap, divide by that component magnitude and use the
quotient for a in the formula above. Otherwise use `w = 1/24`.

This is a local approximation. Multiple crossings, turning points, a
weak field and grazing a labeled voxel can all limit accuracy. It needs
one new interpolated vector per ordinary fine step. With `w` at most 1/8,
the corrected displacement is bounded by 1.5 steps per component and
the half-step prediction by `1.25 + 4/3` steps. At the largest allowed
step their combined distance stays below 1.03 grid units, inside the
chord guard.

Both integrators compensate the accumulated position. Corrected paths
also keep the predicted midpoint as a displacement from that position.
They apply the rounding remainder to the sample and check crossings in
local coordinates. Ordinary paths do this when the longest grid dimension
exceeds `32768 × step`, where the conservative float32 spacing bound can
exceed 1/256 of a step. Translated columns and CUDA linear-memory paths
also use local coordinates. These measures help when the step is small
compared with the absolute grid index.

## Hierarchical solve

| Mode | Initial stride | Step | Downstream probe interval | Donor check |
| --- | ---: | ---: | ---: | --- |
| Fast | 8–32 | 0.75 | 16 | Bracketing neighbors on the two finest levels, wider on coarser levels |
| Balanced | 8–32 | 0.375 | 32 | Bracketing and adjacent neighbors |
| Refined | 8–32 | 0.0625 | 256 | Wide survey, then directional agreement and fine paths |
| Direct | 1 | 0.25 | Disabled | Independent rays |

The steps below describe the hierarchy in fast and balanced modes.
Refined mode uses the same hierarchy for its survey. Its step and
probe interval in the table apply to the fine pass.

1. Use nested seed lattices with spacings `s, s/2, ..., 1`. Include the last
   node of each axis at all levels, even when the final interval is short.
   If no stride is given, start at 8 and double it while the first lattice
   has more than 65,536 nodes, stopping at 32. This bounds the growth of
   the most expensive pass on large grids. An explicit stride overrides
   this heuristic. Direct mode requires one.
   A coverage pass limits the requested initial stride so at least one
   sample of each distinct positive ID and of nonstationary free space,
   if present, is represented. Very small grids also limit the stride.
   The limit is available as `tracer.max_stride`.
2. Trace every selected, active seed on the first lattice both ways, using
   the **full-resolution** field and terminals. A coarse lattice spaces out
   seeds only.
3. At each subsequent level, visit just the new seeds. The narrow check
   takes the two bracketing parents on a newly split axis and the single
   coincident parent on an aligned axis. The wide check adds one neighbor
   on either side. Use the Cartesian product, up to 4 × 4 × 4 parents.
   Balanced mode always uses the wide check. Fast mode switches to the
   narrow check at spacings 2 and 1. Accept a direction only when **all**
   donors agree on its byte. A unanimous zero is possible. Inconsistent
   or masked donors force integration for the affected directions.
4. During integration an optional downstream cache can shorten a path.
   At the default steps fast and balanced modes check every 12 index units. When
   given a different step, round 12 / step up to a power of two in steps,
   capped at 2³⁰. A fixed interval in steps can lose accuracy as the step
   shrinks because a ray starts using nearby answers much sooner along its
   path. An explicit `reuse` overrides the rule. In the narrow case,
   check a containing parent box. In the wide case, check the neighborhood
   around the nearest regular parent node. The cache stores an agreement
   flag per direction for each box. Intersecting the flags of overlapping
   boxes also makes the wide seed check cheap. A unanimous box supplies a
   candidate endpoint. Balanced mode requires two consecutive agreeing box
   probes except on the finest level.
5. When a box lacks agreement, a separate check handles short smooth arcs
   crossing a parent plane. The algorithm estimates a quadratic arc from
   the last two probe positions and their endpoint tangents. Require a
   nearly straight chord, aligned tangents on average, and a bracketed,
   well-conditioned plane crossing. The patch surrounding the crossing on
   that plane must agree in the requested direction. One such crossing is
   enough. This helps long helices whose endpoints change rapidly between
   planes.
6. Finish the whole level before using its labels as donors. No path writes
   to another seed. Thread scheduling cannot decide which trajectory owns a
   sample. Floating-point choices can still affect sensitive endpoints.

### Selecting paths for refinement

With a starting stride greater than one, `mode="refined"` first runs the
wide hierarchy at step 0.75 with downstream probes disabled. It takes
the nominal length `step × max_steps` of the fine pass and rounds up to
a whole number of survey steps. This keeps long connections visible
in the preliminary solution.

For the forward and backward directions separately, keep a positive
survey label if every label within two grid samples on each axis agrees
with it. This is a clipped 5 × 5 neighborhood in 2D and a clipped
5 × 5 × 5 neighborhood in 3D. Three one-dimensional passes suffice in
3D. In each pass a disagreement clears the affected byte to zero, so
it cannot become a positive label in any subsequent pass. A skipped
sample contributes zero. Terminal seeds retain their specified labels.
Stationary seeds stay unknown.

An active direction without agreement starts a corrected fine path.
At each scheduled interval inspect the surviving survey byte nearest
the current position in that direction. Accept it only after two
consecutive probes give the same nonzero ID. This map stays read-only
until all paths finish. No answer computed on a previous simulation
frame or during the fine pass can supply such a vote. Use `reuse=0`
to disable those probes. Use `stride=1` to bypass the whole survey,
including the neighborhood test. With a sparse list of seeds prefer
`connect_points(..., mode="refined")`.

The survey may miss an entire narrow feature. Reducing the fine step
alone cannot fix a direction already accepted from that survey.
Unknown labels can require many fine paths, particularly with trapped
orbits or unlabeled exits. This mode is most useful when many directions
lead to a few large targets and the transitions between them matter.

### Undersampled rotation

A tight helix can advance exactly one turn between consecutive parent
planes. All the parent endpoints could agree while the half-turn between
them leads to a different sector. A 3D check for this problem uses spare
bits in the parent cache. For a parent with a nonzero endpoint, sample
unit tangents u at the node and v one index unit along u. For each axis
with nonzero drift, flag a risk when the projected turn is large relative
to steady motion along that axis.

~~~text
spacing × |(u × v)[i]| > 1.5 × (|u[i]| + 16 × |v[i] − u[i]|)
~~~

The cross product approximates the rotation over one step for a smooth
trajectory. The factor 1.5 corresponds roughly to a quarter turn per parent
interval. The factor 16 reduces sensitivity when the axial component is
itself varying rapidly. Both factors are heuristics. A flag at the lower parent
vetoes seed interpolation across that axis. A flagged parent cannot supply
a box answer downstream. A crossing of the plane normal to a single
flagged axis can still use a unanimous patch on that plane.

Variable pitch adds a second risk. Streamlines starting at neighboring
radii can rotate by different numbers of turns before reaching a target.
Even a unanimous patch within one plane can then hide several changes
of terminal. Estimate the local velocity gradient J by one-sided unit
differences of the index velocity w. Define two measures of strain and
rotation.

~~~text
D = 2 × ||(J + transpose(J)) / 2||²_F
C = ||curl w||²
~~~

Rigid rotation gives D = 0. In a patch with D > C / 256 and
C × spacing² > 10⁻⁸ × ||w||², suppress plane answers. A patch on an
upper edge lacks a full forward difference and receives the same
precaution. On wide levels the test is needed only where a plane could
supply an answer in the absence of full box agreement or across a flagged
turn. On narrow levels with shear, also test for a more sustained turn
using eight times the spacing and a drift-change weight of 1,024 in
place of 16. Such a turn suppresses interpolation across all three axes.
These checks guard against aliasing. A narrow connection can
still lie entirely between the sampled paths.

## Sharing a translated trajectory

Suppose the field is independent of z in index coordinates. Two
trajectories starting at (x, y, k) and (x, y, j) have the same transverse
motion and the same axial displacement until one of them stops. Their
heights differ by the integer k − j. Every crossed voxel face for a
moving path starting at height zero therefore corresponds to a crossing
for each surviving seed in the initial column.

The solver checks the symmetry, packs one velocity per column, records
the first and last free heights and flags gaps between them. It then
integrates each selected column in both directions. Each step needs
only a bilinear sample, including the component along z. When the path
enters a voxel at offset d in a new column, a seed started at height k
is in voxel k + d. Intersect the current interval of starting heights
with the new column's free interval shifted by −d. Resolve the removed
prefix and suffix from the actual 3D labels or exterior ID. For a
column with gaps, inspect the remaining heights for internal hits too.
Keep only the first hit in each direction. Each first hit or domain exit
removes one active seed. Stop as soon as that count reaches zero, even
if gaps or masked heights leave the interval nonempty. The position,
trajectory budget and voxel walk are shared. Labels and masks stay
independent at each height.

This construction works for any permutation of the three axes. In exact
arithmetic translating by an integer commutes with interpolation and
stepping for this field. Float32 roundoff can still separate near-tied
hits and unstable trajectories from direct mode. CPU workers schedule
groups of columns with OpenMP. CUDA uses one thread per column in
separate preparation and integration kernels. Neither method relies on
detecting approximate symmetry in an arbitrary snapshot.

## Execution on CPU and CUDA

The CPU stores the index velocity and a terminal proximity flag in
each node. A two-node halo supplies clamped values at the boundaries.
OpenMP distributes tiles of seeds. Each worker keeps several active
paths, uses xsimd to advance groups of paths and refills the group as
paths finish. For short steps the worker can reuse cell corner values
while still recomputing interpolation weights at each position.

CUDA assigns neighboring seeds to neighboring threads. Each thread
owns both result bytes of its seed. Separate kernel launches ensure
that all labels on a parent level are ready before a finer level uses
them. The packed field normally lives in a four-channel texture.

Fast and balanced solves with larger steps and the preliminary survey
can use hardware texture interpolation. The solver rounds fractional
coordinates to multiples of 1/256 for those lookups and carries the
rounding residual into the next sample. A small persistent drift can
otherwise be lost. Independent paths, paths needing local coordinates,
column solves and steps of at most 0.25 use explicit float32 weights.
Grids exceeding texture dimension limits use linear device memory and
explicit weights as well.

An individual CPU tracer uses separate scratch space for concurrent
solves. Calls on the same CUDA tracer serialize access to its cached
work buffers. A solve returns a completed NumPy map on the host.
`tracer.release_workspace()` frees cached CUDA work arrays without
discarding the field. Later dense calls recreate them on demand.

### Optional CUDA float16 storage

A parallel host pass estimates the largest absolute component after the
spacing transformation. It skips redundant broadcast dimensions when
possible. The solver uses a single power of two for all components, chosen
so the peak normally lies in [2¹⁴, 2¹⁵) after scaling. This leaves headroom
at the upper end of the half-precision range. Each sample is checked for
invalid values in float32 before scaling and rounding. The guard channel
contains zero or one. An active free vector that would vanish completely
during conversion causes construction to raise `ValueError`. The original
speed threshold is also applied to the stored field in scaled units.

Texture reads return float32 values and ray arithmetic stays in float32.
The half-precision snapshot can perturb weak components, nulls and the
phase of long trajectories. The test for a vanished vector cannot catch
partial loss of information. Decreasing `step` cannot undo the initial
rounding. Use the default storage to check convergence.

## Memory budget

Let N be the number of grid points, P the product of the spatial dimensions
after adding four to each, and M the product of `ceil((n - 1) / 2) + 1`
over the spatial dimensions. Approximate byte budgets follow. They exclude
input arrays, runtime overhead and allocator rounding.

| Space | Main arrays |
| --- | --- |
| CPU | 16P + 2N for the snapshot, 2N per output, up to 4M for the per-solve cache and fixed scratch per worker |
| CUDA device | Approximately 16N for the field (8N with float16), 2N for states, 2N for output, up to 4M for the cache, N for an optional mask |
| CUDA setup | Temporarily N bytes of labels plus up to 48 MiB of component staging and the axis metrics. Setup buffers are released before the output is allocated. |
| CUDA host | 2N for each returned result. Non-contiguous inputs need up to 48 MiB of temporary staging during setup. |

For a two-pass refined solve the survey cache and the agreement array
are used at different times. Budget `max(4M, 2N)` bytes in place of
`4M` for them. The GPU keeps the larger buffer for future calls.
On Linux the CPU can request transparent huge pages for up to the first
8 GiB of the packed field. This optional hint does not change any
system setting.

These figures apply to a fixed `Tracer`. A `Series` retains a private N-byte
terminal map on the host. For each CUDA snapshot the staging area and
axis metrics remain allocated for later updates. The terminal byte and a
guard bit live inside the existing state array. Preparing the next field
during tracing can require two full sets of device buffers, or two CPU
field snapshots on a CPU build. A reader, masks and retained outputs add
their own host storage. Release consumed outputs in long loops.

For `connect_points` with K rows on a 64-bit host, allow 8K bytes for
flat indices and 2K for the returned pairs, plus the caller's coordinates.
The temporary CUDA buffer takes 10K bytes. A CUDA tracer allocates dense work
arrays on demand and retains them for reuse. A points-only tracer still needs the full field,
states and temporary setup buffers.

For `connect_columns`, allow an extra 32 bytes per column on the chosen
backend during the solve. A column solve needs the full snapshot and a
dense result. It does not allocate a parent cache.

Both backends can pack aligned float32 data from separate contiguous arrays
or a contiguous stack with a trailing component axis. All-Fortran component
arrays can be read in their own memory order. The CPU also packs general
float32 views directly, including negative and zero strides. CUDA gathers
these views in fixed-size tiles on the host before upload. For components
that are contiguous or broadcast from contiguous profiles of at most 2²²
samples each, CUDA uploads each compact profile once, expanding it directly
into the full device snapshot. Other dtypes or unaligned data can require
full component copies on the host. For minimal extra storage, use uint8
labels and Boolean masks in the order of the components. Spacings and
axis vectors cost only linear storage per axis.

Each dimension must have 2 to 2²² samples. Use a step large enough to
resolve displacements in float32 at the largest coordinate. A compensated
sum reduces accumulation error, but interpolation coordinates are still
stored in single precision.

The hierarchy requires linear memory. In fixed dimension its bookkeeping
is linear in N. Path work depends on the number of directions started and
their lengths. The worst case still traces two full paths per free seed.
A unique off-lattice terminal can reduce the starting stride to one.
Inspect `result.stride` and `result.integrations` when diagnosing an
unexpectedly slow solve. Splitting a large volume into independent boxes
changes the connectivity problem whenever a path needs to cross a box
boundary.
