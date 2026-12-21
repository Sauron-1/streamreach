# Check a connectivity map

A destination can depend on how you label the boundaries, how the
field is sampled, how far you trace, and whether nearby starting points
share labels. Change one of these choices at a time. The checks below
work with NumPy and Streamreach on either backend.

## Check direction and boundaries first

Use a constant field with labeled end planes. The channel in the README
gives one example. Verify a few points with `mode="direct"` and check
that the forward endpoint lies in the direction of increasing physical
coordinate for a positive component. With a decreasing axis, this means
a **smaller** array index.

Before using a simulation field, check the following.

* The components, coordinate vectors, terminal IDs and seed mask use
  the same axis order. All components are sampled at the same positions.
* The free-space mask excludes the terminal samples. A seed placed
  inside a terminal returns the terminal's ID twice.
* All exits of interest are labeled. `outside=0` leaves a box exit
  unknown. To distinguish different exit faces, use distinct IDs in
  `regions` and group them during analysis.
* No unintended missing, infinite or zero values occur near the paths.
  Check the units of `min_speed` after converting to grid units.

## Compare selected paths

This helper checks a dense map at a list of zero-based grid indices.
First it removes label sharing at the map's step size. Then it halves
the step while keeping the same nominal path length.

~~~python
import numpy as np
import streamreach as sr


def check_paths(tracer, result, seeds, *, outside=0):
    seeds = np.asarray(seeds)
    method = "refined" if result.refined else "direct"
    opts = dict(mode=method, outside=outside)
    direct = tracer.connect_points(seeds, step=result.step, max_steps=result.max_steps, **opts)
    finer = tracer.connect_points(
        seeds, step=result.step / 2, max_steps=2 * result.max_steps, **opts
    )
    mapped = result.packed[tuple(seeds.T)]
    return {
        "map_vs_independent": mapped != direct.packed,
        "step_sensitive": direct.packed != finer.packed,
        "unresolved": ~finer.resolved,
    }
~~~

Here is a small example with two exits. For your own map, use the
same tracer, the same `outside` ID and only the seeds you selected.

~~~python
regions = np.zeros((65, 33), dtype=np.uint8)
regions[0, :] = 1
regions[-1, :16] = 2
regions[-1, 16:] = 3
vx = np.ones(regions.shape, dtype=np.float32)
vy = np.full_like(vx, 0.125)
tracer = sr.Tracer((vx, vy), regions)
result = tracer.connect(outside=4)
seeds = np.array([[16, 10], [32, 11], [32, 12], [48, 30]])
flags = check_paths(tracer, result, seeds, outside=4)
for name, flag in flags.items():
    print(name, seeds[flag])
~~~

Include points near the predicted boundary **and** a sample away from
it. A narrow connection can fall between all the coarse seeds and
leave no predicted boundary to inspect. A list of K points needs only
K output pairs. For a dense section use `tracer.connect(mask=section,
mode="direct")`.

A mismatch in the first comparison can come from label sharing or
different interpolation precision. The second comparison probes
sensitivity to step length. Both use the same sampled field and
terminal geometry. Agreement cannot establish that features smaller
than the sampling interval have been resolved.

## Diagnose a discrepancy

| Symptom | Check |
| --- | --- |
| Different labels near a thin feature | Reduce the initial `stride`. Set `reuse=0` to test downstream shortcuts separately. Set `stride=1` to remove all sharing. |
| Changing the refined step has no effect | A label accepted in the preliminary survey bypasses the fine pass. Use `mode="refined", stride=1` or `connect_points`. |
| An endpoint remains unknown | Increase `max_steps` at fixed `step`. Inspect the velocity near nulls and check the exit labels. A step limit alone cannot establish closure. |
| Small changes between frames | Trace the same indices independently in both fields. Compare the two endpoint pairs and transitions into or out of unknown status. |
| Different answers across backends | Use float32 storage, match array layout, fix the step and check independent paths. Grazing a voxel can change the destination after a small perturbation. |

For a magnetic classification, compare `resolved` and `hits(inner_id)`
as well as the ordered pair. A reversal can swap the endpoints while
leaving the number of inner connections unchanged. See `docs/series.md`
for transition counts.

## Work with NumPy files

`examples/magnetosphere.py` reads a directory containing coordinate
vectors `x.npy`, `y.npy` and `z.npy`, component volumes `bx.npy`,
`by.npy` and `bz.npy` and a `regions.npy` terminal volume. Use x, y, z
array order. Label the inner boundary 1 and exterior boundaries 2 or
higher. Pass `--faces` to read `faces.npy` in place of `regions.npy`.

With `FIELD_DIR` set to your input directory, run this from the
Streamreach source folder.

~~~sh
python examples/magnetosphere.py "$FIELD_DIR" --check 256 \
    --save pairs.npy --boundary boundary.npy
~~~

The optional check samples free seeds and traces them independently
at two smaller steps. The saved arrays contain packed uint16 pairs
and a Boolean mask of changes in the number of inner hits.
