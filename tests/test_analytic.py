"""Integer terminal geometry and independent analytic path checks."""

import math

import numpy as np
import pytest
import streamreach as sr
from cases import GENERATORS


@pytest.mark.parametrize(
    "name,n",
    [
        ("tilted", 61),
        ("saddle", 64),
        ("saddle", 65),
        ("dipole", 73),
        ("dipole_uniform", 73),
        ("helix", 65),
        ("vortex", 81),
        ("stripe", 65),
    ],
)
def test_analytic_paths(backend, name, n):
    case = GENERATORS[name](n)
    ijk = np.nonzero(case.labels == 0)
    expected, interior = case.exact(ijk)
    tracer = sr.Tracer(case.field, case.labels, backend=backend, threads=3)
    for mode, h in [("fast", 0.75), ("balanced", 0.375), ("direct", 0.25)]:
        result = tracer.connect(mode=mode, step=h, max_steps=math.ceil(case.max_length / h))
        actual = result.packed[ijk]
        if name == "stripe":
            # A unique label appears only on odd coordinates. A capped
            # stride must recover the stripe, even if it occupies few seeds.
            assert tracer.max_stride == result.stride == 1
            assert np.array_equal(actual, expected)
            continue
        diff = actual != expected
        # The continuum dipole sphere is voxelized. Other cases compare
        # against individual voxel crossings and tolerate a small set of
        # grazing trajectories and the phase error of the coarsest step.
        assert diff.mean() < (0.025 if name == "dipole" else 0.01)
        assert diff[interior].mean() < 0.002
        if name == "vortex":
            assert not np.any(result.resolved[ijk][interior])
        if name == "dipole":
            assert np.any(result.hits(1)[ijk] == 2)
            assert np.any(result.hits(1)[ijk] == 1)


def test_oblique_field_reversal(backend):
    # Change component order, memory order and coordinate scales while
    # reversing the physical field. Reverse both endpoints of the flux
    # reference. The ring of nulls and its separatrix remain sensitive.
    case = GENERATORS["dipole_uniform"](73)
    ijk = np.nonzero(case.labels == 0)
    expected, interior = case.exact(ijk)
    assert set(np.unique(expected)) == {0x0101, 0x0102, 0x0201, 0x0202}
    perm = (2, 0, 1)
    spacing = (-0.5, 1.3, 3.0)
    field = tuple(
        np.asfortranarray(-s * case.field[d].transpose(perm)) for d, s in zip(perm, spacing)
    )
    tags = np.ascontiguousarray(case.labels.transpose(perm))
    result = sr.connect(field, tags, spacing=spacing, backend=backend, threads=3)
    actual = result.packed.transpose(np.argsort(perm))[ijk]
    diff = actual != expected.byteswap()
    # Compare the interpolated, voxelized problem to continuous flux
    # surfaces. Allow a 0.2% transition band and 0.02% in the interior.
    assert diff.mean() < 0.002
    assert diff[interior].mean() < 0.0002


@pytest.mark.parametrize(
    "velocity",
    [
        (0.7, -1.1),
        (1.0, 0.33, -0.47),
        (-1.0, 0.9, -0.36),
        (-0.51, -0.66, 0.57),
    ],
)
def test_independent_ray_box_intersections(backend, velocity):
    """Compare to exact slab intersections on randomly distributed targets."""
    rng = np.random.default_rng(2341)
    shape = (21, 29, 35)[: len(velocity)]
    tags = np.zeros(shape, np.uint8)
    tag_ids = rng.choice(tags.size, tags.size // 42, replace=False)
    tags.ravel()[tag_ids] = rng.integers(1, 255, len(tag_ids), dtype=np.uint8)
    centers = np.column_stack(np.unravel_index(tag_ids, shape))
    mask = np.zeros(shape, bool)
    mask.ravel()[rng.choice(np.flatnonzero(tags == 0), 180, replace=False)] = True
    field = [np.full(shape, v, np.float32) for v in velocity]
    reference = np.asarray(velocity, float) / np.linalg.norm(velocity)
    for step in (1.0, 0.39):
        answer = sr.connect(
            field,
            tags,
            mask=mask,
            outside=255,
            mode="direct",
            step=step,
            backend=backend,
            threads=2,
        )
        assert answer.integrations == 360
        verified = 0
        for point in zip(*np.nonzero(mask)):
            for vector, actual in [(reference, answer.forward), (-reference, answer.backward)]:
                distance_a = (centers - 0.5 - point) / vector
                distance_b = (centers + 0.5 - point) / vector
                enter = np.minimum(distance_a, distance_b).max(axis=1)
                leave = np.maximum(distance_a, distance_b).min(axis=1)
                # This test covers at most 130 float32 steps on axes of
                # length 35. Allow .002 cells for roundoff projected onto
                # shallow slab faces. Do not assert the side of a near tie.
                if np.any((leave >= 0) & (np.abs(leave - enter) < 0.002)):
                    continue
                seen = (leave > enter) & (enter > 0)
                if seen.any():
                    first = np.argmin(np.where(seen, enter, np.inf))
                    expected = tags.ravel()[tag_ids[first]]
                else:
                    expected = 255
                assert actual[point] == expected
                verified += 1
        assert verified > 300


def test_partial_cell_cut_by_a_narrow_terminal(backend):
    # The same ID exists on a large plate and on a separate narrow strip.
    # Direct tracing must honor both regardless of coarse-lattice coverage.
    shape = (81, 37)
    tags = np.zeros(shape, np.uint8)
    tags[0] = 2
    tags[-1] = 3
    tags[21, 9] = 1
    tags[38:62, :5] = 1
    f = (np.ones(shape, np.float32), np.zeros(shape, np.float32))
    answer = sr.connect(f, tags, backend=backend, mode="direct", threads=2)
    assert np.all(answer.forward[1:21, 9] == 1)
    assert np.all(answer.backward[22:-1, 9] == 1)
    assert np.all(answer.forward[1:-1, 10] == 3)


def test_trapped_and_through_flow(backend):
    case = GENERATORS["cells"](44)
    tracer = sr.Tracer(case.field, case.labels, backend=backend, threads=3)
    ijk = np.nonzero(case.labels == 0)
    ref, interior = case.exact(ijk)
    # Several loops with negligible phase sensitivity away from separatrices.
    # Zero means no endpoint was found. The through-flowing slab must resolve.
    for mode in ["fast", "balanced", "refined", "direct"]:
        result = tracer.connect(mode=mode, max_steps=768)
        mismatch = result.packed[ijk] != ref
        assert mismatch[interior].mean() < 0.002
        assert not result.resolved[13, 13, 13]
        assert result.packed[13, 13, 27] == 258


@pytest.mark.parametrize("mode", ["fast", "balanced"])
def test_long_helices(backend, mode):
    # Multiple turns and many exits make neighboring axial planes disagree.
    case = GENERATORS["helix"](84, turns=3.0, sectors=6)
    ids = np.flatnonzero(case.labels == 0)
    ijk = np.unravel_index(ids, case.labels.shape)
    ref, interior = case.exact(ijk)
    result = sr.connect(case.field, case.labels, backend=backend, mode=mode, threads=3)
    mismatch = result.packed[ijk] != ref
    # Permit ambiguous grazing hits and numerical phase error at the wall.
    assert mismatch.mean() < 0.025
    assert mismatch[interior].mean() < 0.002


def test_small_transverse_velocity_on_a_long_axis(backend):
    # At y=2050, half a float32 ULP is 2^-13. The y component of each
    # 1/32 step is smaller than this. The complete path still crosses a
    # y face and the correct terminal is well away from a tie.
    shape = (257, 2107)
    velocity = 0.0035
    field = [np.full(shape, v, dtype=np.float32) for v in (1.0, velocity)]
    tags = np.zeros(shape, np.uint8)
    tags[0] = 3
    tags[-1, ::2] = 7
    tags[-1, 1::2] = 8
    mask = np.zeros(shape, bool)
    mask[1, 2050:2060] = True
    result = sr.connect(
        field,
        tags,
        backend=backend,
        step=1 / 32,
        mode="direct",
        max_steps=9000,
        mask=mask,
        threads=2,
    )
    # The line travels 254.5 cells along x before reaching the upper plate,
    # displacing y by 0.891 cells. The nearest half-integer is 0.391 away.
    assert np.all(result.forward[mask] == tags[-1, 2051:2061])
    assert np.all(result.backward[mask] == 3)


@pytest.mark.parametrize("axis,mode", [(0, "fast"), (1, "balanced"), (2, "balanced")])
def test_helix_pitch_matches_lattice(backend, axis, mode):
    # Each parent interval along the helix axis spans exactly one turn.
    # Agreement on this lattice alone misses intermediate sectors.
    case = GENERATORS["helix"](72, turns=7.5, sectors=6)
    components = list(case.field)
    components[axis], components[2] = components[2], components[axis]
    field = [np.ascontiguousarray(a.swapaxes(2, axis)) for a in components]
    labels = np.ascontiguousarray(case.labels.swapaxes(2, axis))
    result = sr.connect(field, labels, mode=mode, backend=backend, stride=8, threads=3)
    points = np.nonzero(case.labels == 0)
    expected, interior = case.exact(points)
    mismatch = result.packed.swapaxes(axis, 2)[points] != expected
    # Permit phase drift at near-tangent wall events and sector boundaries.
    assert mismatch.mean() < 0.03
    assert mismatch[interior].mean() < 0.003


@pytest.mark.parametrize("turns,edge_turns", [(2.0, 9.0), (8.0, 2.0)])
def test_sheared_helix(backend, turns, edge_turns):
    # The axial drift is steady but rotation varies with radius. Two
    # parent endpoints can agree across a complete turn or a radial fold.
    case = GENERATORS["helix"](64, turns=turns, edge_turns=edge_turns, sectors=2)
    points = np.nonzero(case.labels == 0)
    expected, interior = case.exact(points)
    tracer = sr.Tracer(case.field, case.labels, backend=backend, threads=3)
    for mode in ("fast", "balanced"):
        result = tracer.connect(mode=mode)
        diff = result.packed[points] != expected
        # Linear interpolation changes the pitch of this cubic field.
        # Allow a few percent near the voxel walls and sector boundaries.
        # Fast mode also uses narrower stencils in the interior.
        assert diff.mean() < 0.035
        assert diff[interior].mean() < (0.02 if mode == "fast" else 0.003)


@pytest.mark.parametrize("axis", [0, 2])
def test_delayed_escape_after_many_turns(backend, axis):
    # The nearly stationary axial direction at z=0 is unstable. The
    # trajectory winds repeatedly through almost the same point.
    # In centered coordinates z(t) = 1e-5 * (exp(0.1*t) - 1), so the
    # upper plate at 15.5 is reached by t=143, over 22 turns later.
    # The path length is at most 24*143 + 15.5, below the 4096 budget.
    # Backwards, z approaches -1e-5 and no plate is reached.
    shape = (65, 65, 33)
    a = np.arange(shape[0], dtype=np.float32) - 32
    z = np.arange(shape[2], dtype=np.float32) - 16
    velocity = [-a[None, :, None], a[:, None, None], (z * 0.1 + 1e-6)[None, None, :]]
    field = [np.broadcast_to(v, shape).swapaxes(axis, 2) for v in velocity]
    field[axis], field[2] = field[2], field[axis]
    tags = np.zeros(shape, np.uint8)
    tags[:, :, 0], tags[:, :, -1] = 1, 2
    mask = np.zeros_like(tags, bool)
    mask[::8, ::8, 16] = True
    r = np.hypot(a[:, None], a[None, :])
    mask[:, :, 16] &= (r >= 8) & (r <= 24)
    mask = mask.swapaxes(axis, 2)
    tr = sr.Tracer(field, tags.swapaxes(axis, 2), backend=backend, threads=2)
    # Select seeds on the first lattice to isolate integration from label
    # sharing. Allow rare changes around the almost invariant plane.
    for mode in ("balanced", "fast", "refined"):
        answer = tr.connect(mode=mode, stride=8, mask=mask)
        bad = answer.packed[mask] != 2
        assert bad.mean() < 0.05
