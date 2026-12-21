"""Directed second-pass selection, independent path limits and series lifetimes."""

from contextlib import closing

import numpy as np
import pytest
import streamreach as sr


def profile(shape, order="C"):
    # All paths are straight lines through voxel centers. The stripes
    # on the two caps change different bytes of the ordered label.
    x = np.ones(shape, np.float32, order=order)
    z = np.zeros_like(x)
    components = (x,) + (z,) * (len(shape) - 1)
    tags = np.zeros(shape, np.uint8)
    tags[0] = 17
    tags[0, shape[1] // 2 :] = 31
    tags[-1] = 255
    if len(shape) == 3:
        tags[-1, :, shape[2] // 2 :] = 251
    else:
        tags[-1, : shape[1] // 3] = 251
    return components, tags


def uncertain(byte):
    # Independent dense stencil oracle. Repeating the edges gives the
    # same set of labels as clipping the stencil to the volume.
    width = (5,) * byte.ndim
    v = np.lib.stride_tricks.sliding_window_view(np.pad(byte, 2, mode="edge"), width)
    dims = tuple(range(byte.ndim, v.ndim))
    return (byte == 0) | (v.max(axis=dims) != v.min(axis=dims))


@pytest.mark.parametrize("shape", [(51, 35), (25, 24, 17), (25, 2, 11)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_directional_selection(backend, shape, order):
    field, tags = profile(shape, order)
    tr = sr.Tracer(field, tags, backend=backend)
    for selection in (None, np.random.default_rng(431).random(shape) > 0.03):
        active = tags == 0
        if selection is not None:
            active &= selection
        options = dict(mask=selection, stride=4, reuse=0)
        rough = tr.connect(mode="balanced", step=0.75, **options)
        r = tr.connect(mode="refined", step=0.125, **options)
        assert r.refined and r.reuse == 0 and r.stride == rough.stride
        assert r.step == pytest.approx(0.125) and r.max_steps == 32768
        expected = rough.integrations
        for direction in (rough.forward, rough.backward):
            expected += np.count_nonzero(uncertain(direction) & active)
        assert r.integrations == expected
        # The label is independent of the integration step along an axis.
        expect = np.broadcast_to((tags[0].astype(np.uint16) << 8) | tags[-1], shape).copy()
        expect[tags > 0] = 257 * tags[tags > 0].astype(np.uint16)
        if selection is not None:
            expect[~selection] = 0
        np.testing.assert_array_equal(r.packed, expect)
        tr.release_workspace()


@pytest.mark.parametrize("h", [0.25001, 0.375, 0.75, 1])
def test_refinement_needs_a_smaller_step(h):
    field, tags = profile((9, 8))
    with pytest.raises(ValueError, match="refined"):
        sr.connect(field, tags, backend="cpu", mode="refined", step=h)


def test_refined_budget_and_unknowns(backend):
    field, tags = profile((65, 49))
    tr = sr.Tracer(field, tags, backend=backend)
    r = tr.connect(mode="refined", step=0.125, max_steps=83, reuse=16, stride=4)
    # Ten cells cannot reach either terminal from here. Rays still
    # uncertain on the survey must use the fine step, including the tail
    # after the last complete probe interval.
    assert not r.packed[25:40].any()
    assert np.all(r.backward[2] == tags[0])
    assert np.all(r.forward[-3] == tags[-1])
    independent = tr.connect(mode="refined", stride=1, step=0.125, max_steps=83)
    assert independent.refined
    assert independent.reuse == 0
    assert not independent.packed[25:40].any()
    assert independent.integrations == 2 * np.count_nonzero(tags == 0)
    assert tr.connect(mode="refined").refined


@pytest.mark.parametrize("prefetch", ["none", "read", "prepare"])
def test_refined_sequence(backend, prefetch):
    shape = (33, 21, 18)
    field, labels = profile(shape, order="F")
    x = field[0]
    series = sr.Series(labels, backend=backend)

    def fields():
        for speed in (1, 0, -1, 1):
            x.fill(speed)
            yield field

    with closing(series.map(fields(), prefetch=prefetch, mode="refined")) as stream:
        first, still, back, again = stream
    series.reset()
    assert first.refined and first.step == pytest.approx(1 / 16)
    assert first.reuse == 256
    assert not still.packed[1:-1].any()
    assert not still.integrations
    assert np.all(first.backward[1:-1] == labels[0])
    assert np.all(first.forward[1:-1] == labels[-1])
    assert np.all(back.backward[1:-1] == labels[-1])
    assert np.all(back.forward[1:-1] == labels[0])
    assert np.all(again.forward[1:-1] == labels[-1])
    assert not np.shares_memory(first.packed, again.packed)


def test_refined_layout_and_workspace_changes(backend):
    # A long axis selects ordinary device memory in place of CUDA textures.
    for shape in ((67, 23, 12), (2, 5, 32771)):
        field, tags = profile(shape)
        if shape[0] == 2:
            # Ensure that the long dimension has moving seeds and the
            # other dimensions still cover both neighborhood edges.
            field = (field[1], field[0], field[2])
            tags.fill(0)
            tags[:, 0] = 32
            tags[:, -1] = 218
        kwargs = dict(backend=backend)
        if backend == "cuda":
            kwargs["storage"] = "float16"
        tr = sr.Tracer(field, tags, **kwargs)
        for mode in ("balanced", "refined", "direct", "refined"):
            r = tr.connect(mode=mode, step=0.125, max_steps=1200)
            if shape[0] == 2:
                assert np.all(r.packed[:, 1:-1] == 32 * 256 + 218)
            else:
                assert np.all(r.backward[1:-1] == tags[0])
                assert np.all(r.forward[1:-1] == tags[-1])
        tr.release_workspace()
        assert tr.connect(mode="refined", step=0.125, max_steps=1200).resolved.all()


@pytest.mark.parametrize("interval", [0, 16, 512])
def test_refined_crossings(backend, interval):
    from cases import tilted

    case = tilted(44)
    ids = np.nonzero(case.labels == 0)
    expected, separated = case.exact(ids)
    result = sr.connect(
        case.field,
        case.labels,
        backend=backend,
        mode="refined",
        step=1 / 16,
        max_steps=1401,
        reuse=interval,
    )
    wrong = result.packed[ids] != expected
    # Closely tied face crossings are sensitive to roundoff. Away from
    # these ties use the same interior criterion as the analytic suite.
    assert wrong.mean() < 0.01
    assert wrong[separated].mean() < 0.002


def test_refined_recirculation(backend):
    # In this affine field circles well inside the square cannot meet
    # a wall. No positive downstream vote should be available to them.
    x, y = np.mgrid[-22:23, -22:23].astype(np.float32)
    tags = np.zeros_like(x, dtype=np.uint8)
    tags[[0, -1], :] = 11
    tags[:, [0, -1]] = 31
    tracer = sr.Tracer((-y, x), tags, backend=backend, min_speed=0.01)
    result = tracer.connect(mode="refined", step=0.125, max_steps=1057, stride=4)
    assert not result.packed[x * x + y * y < 100].any()
    assert np.all(result.hits(31)[:, [0, -1]] == 2)
    assert np.all(result.resolved[tags != 0])


def test_refined_outside_and_inactive_rows(backend):
    # The physical flow is to increasing x. The increasing index points
    # toward decreasing x. Each independent row has one interior end.
    shape = (39, 25)
    x = -(np.arange(shape[0]) ** 1.1)
    y = np.linspace(0, 1, shape[1])
    u = np.ones(shape, np.float32)
    u[:, 11:14] = 0.001
    v = np.zeros_like(u)
    labels = np.zeros(shape, np.uint8)
    labels[-1] = 123
    mask = np.ones(shape, bool)
    mask[2, 6:-5] = False
    mask[-1, ::2] = False
    series = sr.Series(labels, axes=(x, y), backend=backend, min_speed=0.01)
    for speed in (1, -1):
        r = series.connect((u * speed, v), mode="refined", step=1 / 8, mask=mask, outside=246)
        expected = np.full(shape, 123 * 256 + 246 if speed > 0 else 246 * 256 + 123, np.uint16)
        expected[:, 11:14] = 0
        expected[-1] = 123 * 257
        expected[~mask] = 0
        np.testing.assert_array_equal(r.packed, expected)
    series.reset()


def test_refined_alias_on_final_lattice(backend):
    from cases import helix

    # An advance of two grid cells along the axis is a complete turn.
    # Even planes can agree on a sector, with odd planes half a turn away.
    # The preliminary pass must preserve the intervening uncertainty.
    case = helix(40, turns=14.0, sectors=6)
    seeds = np.nonzero(case.labels == 0)
    expected, interior = case.exact(seeds)
    result = sr.connect(
        case.field,
        case.labels,
        backend=backend,
        mode="refined",
        stride=8,
        step=0.25,
        max_steps=4 * case.max_length,
        threads=3,
    )
    wrong = result.packed[seeds] != expected
    # Do not count near-tied sectors or grazing wall contacts here.
    assert wrong[interior].mean() < 0.005


@pytest.mark.parametrize("order", ["C", "F"])
def test_piecewise_linear_shear(backend, order):
    # Each z has dy/dx = g(x,z), independently of y. The sampled
    # field has a jump in its derivative at each integer x. Integrate
    # g exactly with trapezoids, including partial cells at both ends.
    nx, ny, nz = 97, 81, 19
    shape = nx, ny, nz
    rng = np.random.default_rng(14693)
    g = rng.uniform(-0.8, 0.8, (nx, nz)).astype(np.float32)
    u = np.ones(shape, np.float32, order=order)
    v = np.empty_like(u)
    v[:] = g[:, None, :]
    tags = np.zeros(shape, np.uint8)
    codes = np.arange(1, ny + 1, dtype=np.uint8)[:, None]
    tags[0] = codes
    tags[-1] = ny + codes
    g = g.astype(float)
    integral = np.zeros_like(g)
    integral[1:] = np.cumsum((g[1:] + g[:-1]) / 2, axis=0)
    left = (3 * g[0] + g[1]) / 8
    right = integral[-2] + (3 * g[-2] + g[-1]) / 8
    # All starts are on the center row. Allow one cell for internal
    # extrema of the integral before reaching a wall.
    mid = ny // 2
    assert np.ptp(integral, axis=0).max() + 1 < mid
    positions = mid - integral[1:-1, :, None] + np.stack((left, right), axis=-1)
    rows = np.floor(positions + 0.5)
    targets = rows.astype(int) + [1, 1 + ny]
    margin = 0.5 - abs(positions - rows)
    selection = np.zeros(shape, bool)
    selection[1:-1, mid] = True
    seeds = np.argwhere(selection)
    order_idx = rng.permutation(len(seeds))
    tr = sr.Tracer((u, v, np.zeros_like(u)), tags, backend=backend)
    opts = dict(mode="refined", step=1 / 8, max_steps=nx * 12)
    compact = tr.connect_points(seeds[order_idx], **opts)
    dense = tr.connect(mask=selection, stride=1, **opts)
    assert not dense.packed[~selection].any()
    for r, ids in ((compact, np.argsort(order_idx)), (dense, selection)):
        assert r.stride == 1 and r.refined and r.reuse == 0
        assert r.integrations == 2 * len(seeds)
        actual = np.column_stack((r.backward[ids], r.forward[ids])).reshape(targets.shape)
        wrong = actual != targets
        # Allow near ties and error in the last numerical chord.
        # Moving 0.05 of a cell is well above the expected accumulated
        # integration error at this resolution on the short profiles.
        assert wrong.mean() < 0.015
        assert not wrong[margin > 0.05].any()


def test_refined_compact_seeds(backend):
    field, tags = profile((33, 17), order="F")
    field[0][:, 3] = 1e-7
    tr = sr.Tracer(field, tags, backend=backend, min_speed=0.001)
    coords = np.array([[20, 12], [0, 1], [4, 3], [6, 0], [20, 12], [32, 1]])
    r = tr.connect_points(coords, mode="refined")
    assert r.refined and r.step == pytest.approx(1 / 16)
    assert r.stride == 1 and r.reuse == 0
    np.testing.assert_array_equal(r.backward, [31, 17, 0, 17, 31, 251])
    np.testing.assert_array_equal(r.forward, [255, 17, 0, 251, 255, 251])
    tiny = tr.connect_points(coords, mode="refined", step=0.125, max_steps=9)
    assert tiny.packed[0] == tiny.packed[3] == tiny.packed[4] == 0
    empty = tr.connect_points(coords[:0], mode="refined")
    assert not empty.integrations and empty.refined and empty.packed.shape == (0,)
    assert not tr.connect_points(coords[:1]).refined
    for mode in ("fast", "balanced", "invalid"):
        with pytest.raises(ValueError, match="mode"):
            tr.connect_points(coords, mode=mode)
    with pytest.raises(ValueError, match="refined"):
        tr.connect_points(coords, mode="refined", step=0.5)


@pytest.mark.parametrize("mode", ["direct", "refined"])
def test_interpolation_on_long_axis(backend, mode):
    # At this offset float32 rounds in units of the full step.
    # Opposite successive transverse speeds bound all y excursions.
    origin, n = 1 << 19, 512
    slopes = np.random.default_rng(89781).uniform(-0.94, 0.94, n // 2)
    g = np.column_stack((slopes, -slopes)).ravel().astype(np.float32)
    shape = (origin + n, 5)
    tags = np.zeros(shape, np.uint8)
    tags[origin] = np.arange(1, 6)
    tags[-1] = np.arange(6, 11)
    u, v = np.ones(shape, np.float32), np.zeros(shape, np.float32)
    v[origin:] = g[:, None]
    integral = np.zeros(n)
    g = g.astype(float)
    integral[1:] = np.cumsum((g[:-1] + g[1:]) / 2)
    # At half of an interval where the slope goes from g to -g
    # the partial integral is g/4.
    caps = np.array([g[0] / 4, integral[-2] + g[-2] / 4])
    y = 2 + caps - integral[1:-1, None]
    rows = np.floor(y + 0.5)
    expected = rows.astype(int) + [1, 6]
    seeds = np.column_stack((origin + np.arange(1, n - 1), np.full(n - 2, 2)))
    tr = sr.Tracer((u, v), tags, backend=backend)
    r = tr.connect_points(seeds, mode=mode, step=1 / 16)
    wrong = np.column_stack((r.backward, r.forward)) != expected
    # A two percent cell margin is generous for 1/16 steps on this
    # profile, yet small enough to detect lost subcell displacements.
    assert not wrong[abs(y - rows) < 0.48].any()
    assert wrong.mean() < 0.01
