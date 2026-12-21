"""Translation of entire seed columns through nonuniform target geometry."""

import numpy as np
import pytest
import streamreach as sr
from cases import helix, tilted


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("order", ["C", "F"])
def test_interval_holes(backend, axis, order):
    shape = (19, 31, 43)
    field = [np.zeros(shape, dtype=np.float32, order=order) for _ in shape]
    vel = np.moveaxis(field[axis], axis, 0)
    vel.fill(1)
    vel[:, 0, 1] = 0
    rng = np.random.default_rng(83)
    tags = np.zeros(shape, dtype=np.uint8, order=order)
    target = rng.random(shape) < 0.22
    tags[target] = rng.choice([1, 2, 10, 255], target.sum())
    planes = np.moveaxis(tags, axis, 0)
    planes[:, 0, 0] = 3
    planes[:, 0, 1] = 0
    tracer = sr.Tracer(field, tags, backend=backend, threads=3)
    for mask, outside in ((None, 0), (rng.random(shape) < 0.41, 252)):
        answer = tracer.connect_columns(axis - 3, mask=mask, outside=outside)
        selected = np.ones(shape, bool) if mask is None else mask
        selected = np.moveaxis(selected, axis, 0)
        active = np.any(selected & (planes == 0) & (vel != 0), axis=0)
        assert answer.integrations == 2 * np.count_nonzero(active)
        assert answer.stride == 1 and answer.reuse == 0
        for reverse, result in ((False, answer.backward), (True, answer.forward)):
            actual = np.moveaxis(result, axis, 0)
            # The closest upstream target can be computed by a scan. Unselected
            # terminals still intercept trajectories from selected seeds.
            nearest = np.full(planes.shape[1:], outside, np.uint8)
            indices = range(len(planes))
            for k in reversed(indices) if reverse else indices:
                nearest = np.where(planes[k], planes[k], nearest)
                wanted = np.where(selected[k] & (vel[k] != 0), nearest, 0)
                assert np.array_equal(actual[k], wanted)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_oblique(backend, axis):
    case = tilted(43)
    tracer = sr.Tracer(case.field, case.labels, backend=backend, threads=3)
    selected = np.where(case.labels == 0)
    expected, interior = case.exact(selected)
    out = tracer.connect_columns(axis, step=0.375)
    actual = out.packed[selected]
    # Interior ray/box crossings are separated by more than one time unit.
    assert np.array_equal(actual[interior], expected[interior])
    assert np.mean(actual != expected) < 0.002
    short = tracer.connect_columns(axis, step=0.375, max_steps=1)
    assert not short.packed[selected].any()


def test_sheared_helix(backend):
    case = helix(64, turns=2, edge_turns=9, sectors=2)
    selected = np.where(case.labels == 0)
    expected, interior = case.exact(selected)
    tracer = sr.Tracer(case.field, case.labels, backend=backend, threads=3)
    result = tracer.connect_columns(-1, step=0.375)
    assert result.integrations <= 2 * 64**2
    bad = result.packed[selected] != expected
    # Allow for interpolation of the cubic field and a 1.5-cell margin
    # around the cap partitions and wall in the geometric test.
    assert bad.mean() < 0.03
    assert bad[interior].mean() < 0.002


def test_reject_invalid_symmetry(backend):
    field = np.ones((9, 13, 11, 3), np.float32)
    tags = np.zeros(field.shape[:-1], np.uint8)
    tags[0] = 1
    # The check includes terminal samples and is independent of the mask.
    field[0, :, -1, 1] = 5
    tracer = sr.Tracer(field, tags, backend=backend, threads=2)
    with pytest.raises(ValueError, match="varies"):
        tracer.connect_columns(2, mask=tags == 0)
    with pytest.raises(ValueError, match="varies"):
        tracer.connect_columns(0, mask=np.zeros_like(tags))
    assert tracer.connect_columns(1, outside=2).resolved.all()
    for axis in (-4, 3, 1.5, False):
        with pytest.raises((TypeError, ValueError)):
            tracer.connect_columns(axis)
    two = sr.Tracer(field[0, ..., :2], tags[0], backend=backend)
    with pytest.raises(ValueError, match="3D"):
        two.connect_columns(0)
    # Even a constant physical velocity can vary in index coordinates.
    axes = [np.arange(n, dtype=float) for n in tags.shape]
    axes[1] **= 2
    metric = sr.Tracer(field, tags, axes=axes, backend=backend)
    with pytest.raises(ValueError, match="varies"):
        metric.connect_columns(1)


@pytest.mark.skipif(not sr.cuda_devices(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(3, 5, 91), (3, 5, 32771)])
def test_half_storage(shape):
    # Force a linear allocation as well as a regular 3D CUDA texture.
    z = np.zeros(shape, np.float32)
    tracer = sr.Tracer([z, z + 1, z], z.astype(np.uint8), backend="cuda", storage="float16")
    result = tracer.connect_columns(2, outside=255, max_steps=20)
    assert result.storage == "float16"
    assert np.all(result.packed == 65535)
    assert result.integrations == 2 * shape[0] * shape[1]


def test_transverse_targets(backend):
    # The moving column enters a different set of gaps at every crossing.
    # Use a scan in the direction of flow, transverse to the repeated axis.
    shape = (71, 11, 37)
    rng = np.random.default_rng(1234)
    zero = np.zeros(shape, np.float32)
    field = (zero + 1, zero, zero)
    tags = np.zeros(shape, np.uint8)
    target = rng.random(shape) < 0.25
    tags[target] = rng.choice([1, 3, 55, 123, 255], target.sum())
    tags[:, :, 2] = 0
    tags[:, :, -3] = 255
    tracer = sr.Tracer(field, tags, backend=backend, threads=2)
    for outside in (0, 253):
        mask = rng.random(shape) < 0.06
        mask[:, 1, 2] = True
        mask[10] = False
        result = tracer.connect_columns(2, outside=outside, mask=mask)
        assert result.integrations == 2 * np.count_nonzero(np.any(mask & (tags == 0), axis=2))
        for direction, hits in [(1, result.backward), (-1, result.forward)]:
            first = np.full(shape[1:], outside, np.uint8)
            for i in range(shape[0])[::direction]:
                first = np.where(tags[i], tags[i], first)
                assert np.array_equal(hits[i], np.where(mask[i], first, 0))


def test_no_targets(backend):
    shape = (19, 13, 11)
    tags = np.zeros(shape, np.uint8)
    flow = np.ones(shape, np.float32)
    tracer = sr.Tracer((flow, flow, flow), tags, backend=backend)
    answer = tracer.connect_columns(0)
    assert not answer.packed.any() and answer.integrations == 0
    assert tracer.connect_columns(0, outside=3).resolved.all()
    flow[-1] = 0.25
    tracer = sr.Tracer((flow, flow, flow), tags, backend=backend)
    with pytest.raises(ValueError, match="varies"):
        tracer.connect_columns(0)
