# Trace successive fields

Use `Series` when every field has the same sample positions and terminal
IDs. Each output describes the streamlines of a single steady field.
The solver reuses geometry and storage and recomputes destinations
from the current field. Even a change far downstream can redirect a
streamline whose starting velocity stayed the same.

## Loop over snapshots

This example changes the transverse component of a 2D flow. The
channel has an inlet (ID 1) and two outlets (IDs 2 and 3).

~~~python
from contextlib import closing

import numpy as np
import streamreach as sr

regions = np.zeros((65, 33), dtype=np.uint8)
regions[0] = 1
regions[-1, :16] = 2
regions[-1, 16:] = 3
free = regions == 0


def fields():
    u = np.ones(regions.shape, dtype=np.float32)
    v = np.empty_like(u)
    for slope in (0.0, 0.1, -0.1):
        v.fill(slope)
        yield u, v


series = sr.Series(regions)
previous = None
with closing(series.map(fields(), prefetch="read")) as results:
    for frame, current in enumerate(results):
        counts = current.class_counts(2, previous=previous, mask=free)
        if previous is None:
            print(frame, "initial counts", counts)
        else:
            print(frame, "new connections to outlet 2", counts[1, 2])
            print(frame, "became unknown", counts[1:, 0].sum())
        previous = current

series.reset()
~~~

Replace `fields()` with a reader yielding one tuple of components or
one component-last array per frame. The reader may refill its buffers
when the generator resumes. A result keeps its own labels, even after
the next call or a reset.

## Select a calling pattern

~~~text
sr.Series(regions, *, spacing=None, axes=None, min_speed=0.0,
          backend="auto", threads=0, device=0, storage="float32")
series.connect(field, **options)
series.map(fields, *, prefetch="read", **options)
series.reset()
~~~

The constructor takes the grid and execution options from `docs/api.md`.
Pass the same solve options as `Tracer.connect`, including `mask`,
`mode`, `outside` and `step`. Use `series.connect(field, **options)`
inside your own loop when those options change with the frame.
Construct a new series if the coordinates, spacing or terminal IDs change.

`series.map` takes an iterable and yields one result per field in
input order. The solve options apply to the whole iteration.

| `prefetch` | When to use it | Work in progress |
| --- | --- | --- |
| `"none"` | You may stop after any frame or need to control exactly when files are opened. | Read and trace one field on demand. |
| `"read"` | You want to overlap reading or decompression with tracing. This is the default. | The calling thread requests the next field while a worker traces the current snapshot. |
| `"prepare"` | There is room for a second snapshot and you want to overlap packing or uploading with tracing. | Prepare the next field and launch its solve before yielding the current map. |

Both prefetching modes read ahead by one field. Waiting for the next
field can delay the first result. If a later read or upload fails, the
last successful map is yielded before the error. Use `closing` as above
if a loop may stop early. Closing waits for work already submitted.
Manage the reader's own file handles separately.

Calls on one series cannot overlap. A prefetching iterator holds the
series until it finishes or closes. Use a separate series for each
concurrent consumer. Set `threads` to leave room for a parallel reader.

## Read the transition table

`class_counts(k, mask=free)` returns four counts for region `k`.
Passing `previous` changes the result to a 4 × 4 table. Rows are
previous classes and columns are current classes.

| Index | Class | Magnetic interpretation for an inner boundary `k` |
| --- | --- | --- |
| 0 | At least one endpoint unknown | Unresolved |
| 1 | Both known, zero hits on `k` | Exterior |
| 2 | Both known, one hit on `k` | Open |
| 3 | Both known, two hits on `k` | Closed |

The following function assumes an inner boundary labeled 1 and
exterior terminals with other positive IDs. Its arguments
`previous` and `current` must cover the same seeds in the same order.

~~~python
def transitions(previous, current, selection):
    table = current.class_counts(1, previous=previous, mask=selection)
    known = table[1:, 1:]
    return {
        "changed_class": known.sum() - np.trace(known),
        "opened": table[3, 2],
        "closed": table[2, 3],
        "became_unknown": table[1:, 0].sum(),
        "newly_resolved": table[0, 1:].sum(),
    }
~~~

If seed selection changes, pass the intersection of both selections
and the free-space mask. The method checks shapes. You must check
coordinate alignment and, for point lists, row order. A reversal
of the two endpoints leaves the hit count unchanged. Compare
`previous.packed` with `current.packed` to detect ordered changes.

## Control memory and consistency

* Consume results as they arrive. Keep only the previous map if you
  need transitions. Every retained dense map stores two bytes per
  grid point. A slice of a label view can keep the whole map alive.
  Use `.copy()` to retain just that slice.
* Include the read-ahead field in the host memory budget. For
  `"prepare"` also budget a second native snapshot and work buffers.
  See `docs/algorithm.md` for array sizes.
* `series.reset()` releases retained native field and work arrays.
  The original geometry stays available. The next field selects the
  internal storage order again.
* Keep input layout, backend and storage precision consistent when
  studying small changes. The first field sets the internal layout.
  A different evaluation order can alter paths near an interface.
  Check a common sample on both frames as in `docs/validation.md`.

Run `python examples/frames.py` for a complete example of a reader that
refills its input arrays as the downstream velocity changes.
