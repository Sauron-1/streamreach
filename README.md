# Streamreach

Streamreach tells you where each streamline ends in a steady 2D or 3D
vector field. Label the regions where tracing should stop. For each
starting grid point, you get the first region reached along the field
and the first reached against it. Use these maps to identify magnetic
connections or to see which inlet feeds each outlet.

## Install from source

Use Python 3.9 or newer with development headers and a C++17 compiler
with OpenMP. From the directory containing this README, run the following
commands in a Unix shell.

~~~sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
~~~

The default build runs on the CPU. For pybind11 and xsimd, CMake
first checks `thirdparty/pybind11` and `thirdparty/xsimd` in this
directory for source checkouts. It then looks for installed packages
and uses Git to fetch missing dependencies from GitHub.

For NVIDIA GPU support, use this install command with the CUDA toolkit
and a visible GPU. The CUDA build also supports CPU calculations.

~~~sh
python -m pip install . -Ccmake.define.STREAMREACH_CUDA=ON
~~~

See `docs/build.md` for macOS, offline installation, CMake and tests.

## Trace a channel

Use 0 for free space and integers from 1 to 255 for terminal regions.
Here a field pointing along the first axis carries flow from region 1
to region 2.

~~~python
import numpy as np
import streamreach as sr

regions = np.zeros((65, 33), dtype=np.uint8)
regions[0, :] = 1
regions[-1, :] = 2
u = np.ones(regions.shape, dtype=np.float32)
v = np.zeros_like(u)

result = sr.connect((u, v), regions)
print(result.backward[32, 16], result.forward[32, 16])  # 1 2
~~~

Both arrays have the shape of `regions`. A selected terminal has its
own ID in both directions. A zero endpoint means the destination is
unknown. Pass `outside=3` to label exits through an otherwise unlabeled
box face.

For your own field, supply one equally shaped array per grid axis or
stack components along the last axis. If you index a volume as
`b[x, y, z]`, pass `(bx, by, bz)`. For a stretched Cartesian grid add
`axes=(x, y, z)` with one coordinate vector per axis. For uniform
spacing use `spacing=(dx, dy, dz)`. The default spacing is one.

## Classify magnetic connections

For a magnetic field, give the inner boundary ID 1 and use IDs 2 or
higher for exterior terminals. You can use a single exterior ID if the
exit side is unimportant. The same operations work on the channel above.

~~~python
free = regions == 0
known = free & result.resolved
hits = result.hits(1)
closed = known & (hits == 2)
open_lines = known & (hits == 1)
exterior = known & (hits == 0)
unknown = free & ~result.resolved
interface = result.boundary(1, mask=free)
~~~

`boundary` marks both sides of a change in hit count between resolved
neighbors sharing a face. A line that runs out of steps can have an
unknown endpoint. Keep those points separate when counting closed lines.

## Choose a tracing method

| Task | Call |
| --- | --- |
| Trace one field | `sr.connect(field, regions)` |
| Query one field repeatedly | `tracer = sr.Tracer(field, regions)`, then `tracer.connect(mask=selection)` |
| Trace a list of integer grid indices independently | `tracer.connect_points(seeds)` |
| Trace fields arriving on the same grid and terminals | `series = sr.Series(regions)`, then `series.connect(field)` for each frame |

The default `mode="balanced"` infers a destination when nearby starts
agree. This can miss a narrow connection. Use `mode="refined"`
to retrace directions near disagreements or `mode="direct"` to trace
every selected start independently. Set `backend="cpu"` or
`backend="cuda"` to require a backend. The default `"auto"` uses
CUDA when available.

## Guides and examples

* `docs/api.md` covers inputs, solver options and result arrays.
* `docs/series.md` shows how to stream frames and count changes.
* `docs/validation.md` shows how to check uncertain connections.
* `docs/algorithm.md` explains integration, label sharing and memory use.

Run these examples from the source directory without any simulation files.

~~~sh
python examples/dipole.py --size 65
python examples/frames.py --prefetch read
~~~

## Credits and license

Junyi Ren ([jyren9871@gmail.com](mailto:jyren9871@gmail.com)) is the
author and maintainer. OpenAI Codex, an AI coding assistant, contributed
to the tracing algorithms, CPU and CUDA implementations,
Python interface, tests and documentation.

Streamreach is released under the MIT license. See `LICENSE` and
`THIRD_PARTY_NOTICES.md` for the terms. Use `CITATION.cff` to cite the
software.
