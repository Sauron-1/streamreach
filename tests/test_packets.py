"""Check line lifetimes in mixed-length batches against axis-aligned channels."""

import numpy as np
import pytest
import streamreach as sr


def channels():
    shape = (83, 15, 17)
    rng = np.random.default_rng(8824)
    u = rng.choice(np.array([-2.0, 0, 1.0], np.float32), shape[1:])
    # Alternate motion, stationary seeds and a wide spread of exit distances.
    field = (np.broadcast_to(u, shape),) + (np.broadcast_to(np.float32(0), shape),) * 2
    start = rng.integers(0, 29, shape[1:])
    stop = rng.integers(49, shape[0], shape[1:])
    a = rng.integers(1, 128, shape[1:], dtype=np.uint8)
    b = rng.integers(128, 256, shape[1:], dtype=np.uint8)
    labels = np.zeros(shape, np.uint8)
    y, z = np.indices(shape[1:])
    labels[start, y, z] = a
    labels[stop, y, z] = b
    x = np.arange(shape[0])[:, None, None]
    inside = (x > start) & (x < stop)
    return field, labels, inside, x - start - 0.5, stop - x - 0.5, a, b


@pytest.mark.parametrize("step", [0.03125, 0.0625, 0.37, 0.61])
@pytest.mark.parametrize("threads", [1, 3])
def test_mixed_retirements_and_partial_budget(backend, step, threads):
    field, tags, inside, left, right, low, high = channels()
    tracer = sr.Tracer(field, tags, backend=backend, threads=threads)
    rng = np.random.default_rng(3120)
    # Include duplicates, terminal starts and an incomplete final group.
    seeds = rng.integers(0, tags.shape, size=(2783, 3))
    seeds[1:4] = seeds[0]
    coords = tuple(seeds.T)
    u = field[0]
    for n in (1, 17, 31, 32, 33, 63, 64, 65, 127, 160, 401):
        length = step * n
        lower = np.where(left <= length, low, 0)
        upper = np.where(right <= length, high, 0)
        fwd = np.where(u > 0, upper, lower).astype(np.uint16)
        bwd = np.where(u > 0, lower, upper).astype(np.uint16)
        expected = np.where(u == 0, 0, fwd | (bwd << 8))
        # Stay clear of a half-voxel tie. Even summing 401 float32 updates
        # without compensation on this 83-node grid costs <0.003 cells.
        clear = (np.abs(left - length) > 0.004) & (np.abs(right - length) > 0.004)
        valid = inside & clear
        result = tracer.connect(mode="direct", step=step, max_steps=n, mask=inside)
        assert np.array_equal(result.packed[valid], expected[valid])
        assert not result.packed[~inside].any()
        points = tracer.connect_points(seeds, step=step, max_steps=n)
        chosen = valid[coords]
        assert np.array_equal(points.packed[chosen], expected[coords][chosen])
        at_wall = tags[coords] != 0
        assert np.array_equal(points.packed[at_wall], 257 * tags[coords][at_wall].astype(np.uint16))


@pytest.mark.parametrize("reuse", [None, 0, 1, 2, 16, 32, 64, 1 << 30])
def test_scheduled_checks_and_refills(backend, reuse):
    shape = (19, 23, 48)
    start = np.zeros(shape, np.uint8)
    start[:, :, 0] = 1
    start[:, :, -1] = 2
    # Resolve the reversals on the parent lattice for the approximate
    # method. Direct tracing also resolves isolated one-row reversals.
    y = np.arange(shape[1])[None, :, None]
    positive = y % 3 if reuse is None else (y // 5) % 2
    sign = np.broadcast_to(np.where(positive, 1, -1).astype(np.float32), shape)
    zero = np.broadcast_to(np.float32(0), shape)
    tracer = sr.Tracer((zero, zero, sign), start, backend=backend, threads=2)
    options = dict(mode="direct") if reuse is None else dict(stride=2, reuse=reuse)
    result = tracer.connect(step=0.375, max_steps=128, **options)
    expected = np.where(sign > 0, 0x0102, 0x0201)
    assert np.all(result.packed[:, :, 1:-1] == expected[:, :, 1:-1])
    assert np.all(result.packed[:, :, 0] == 257)
    assert np.all(result.packed[:, :, -1] == 514)
