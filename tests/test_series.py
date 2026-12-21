"""Frame lifetimes, fixed geometry, and bounded read-ahead."""

from contextlib import closing
from threading import get_ident

import numpy as np
import pytest
import streamreach as sr


def channel(shape):
    labels = np.zeros(shape, np.uint8)
    labels[0] = 219
    labels[-1] = 7
    return labels


def uniform(shape, speed, order="C"):
    x = np.full(shape, speed, dtype=np.float32, order=order)
    return (x,) + (np.zeros_like(x),) * (x.ndim - 1)


@pytest.mark.parametrize("shape", [(51, 32), (29, 24, 19)])
@pytest.mark.parametrize("first", ["C", "F"])
def test_snapshot_and_changing_layout(backend, shape, first):
    labels = channel(shape)
    axes = [np.linspace(0, n - 1, n) for n in shape]
    axes[0] = -np.cumsum(np.linspace(1, 1.5, shape[0]))
    series = sr.Series(labels, axes=axes, backend=backend, min_speed=0.2)
    # Mutating the inputs cannot move the walls or flip the axis back.
    labels.fill(0)
    axes[0] *= -1
    expected = 7 * 256 + 219
    result = series.connect(uniform(shape, 1, first))
    assert np.all(result.packed[1:-1] == expected)
    assert result.backend == backend
    assert np.all(result.packed[0] == 219 * 257)
    assert np.all(result.packed[-1] == 7 * 257)
    old = result.packed
    stacked = np.stack(uniform(shape, -1), axis=-1)
    reverse = series.connect(stacked, mode="fast")
    assert np.all(reverse.packed[1:-1] == 219 * 256 + 7)
    reverse.packed[:] = 0
    # Angular direction stays constant in each of these fields. The
    # smallest active index speed is >0.6 and the largest inactive <0.1.
    zero = np.broadcast_to(np.float32(0), shape)
    low = np.broadcast_to(np.float32(0.05), shape)
    for inactive in (zero, low, np.full(shape, np.nan, np.float32)):
        still = series.connect((inactive,) + (zero,) * (len(shape) - 1))
        assert not still.integrations
        assert not still.packed[1:-1].any()
    flow = np.ones(shape, np.float32)[::-1, ...]
    resumed = series.connect((flow,) + (zero,) * (len(shape) - 1), mode="direct")
    assert np.all(resumed.packed[1:-1] == expected)
    assert not np.shares_memory(old, resumed.packed)
    assert np.all(old[1:-1] == expected)
    series.reset()
    assert np.all(series.connect(stacked).packed[1:-1] == 219 * 256 + 7)
    assert np.all(old[1:-1] == expected)


def test_recompute_stride_and_seed_selection(backend):
    shape = (65, 73)
    series = sr.Series(np.zeros(shape, np.uint8), backend=backend)
    flowing = uniform(shape, 1)
    assert series.connect(flowing, outside=43).stride == 8
    one = uniform(shape, 0)
    one[0][11, 20] = 1
    result = series.connect(one, outside=43)
    assert result.stride == 1
    assert result.integrations == 2
    assert not series.connect(flowing).packed.any()
    mask = np.zeros(shape, dtype=bool)
    mask[5:18, 7:16] = True
    selected = series.connect(flowing, outside=43, mask=mask)
    assert selected.stride == 8
    assert np.all(selected.packed[mask] == 43 * 257)
    assert not selected.packed[~mask].any()
    mask.fill(False)
    empty = series.connect(flowing, mask=mask, outside=43)
    assert not empty.integrations
    assert not empty.packed.any()
    assert np.all(series.connect(flowing, outside=8).packed == 8 * 257)


@pytest.mark.parametrize("prefetch", ["none", "read", "prepare"])
def test_map_in_order_with_reused_input(backend, prefetch):
    shape = (39, 25, 16)
    series = sr.Series(channel(shape), backend=backend, threads=2)
    field = uniform(shape, 0, "F")
    speeds = [1, -1, 0, 1, 0, -1, 1] * 3
    calls = []
    owner = get_ident()

    def frames():
        for i, speed in enumerate(speeds):
            assert get_ident() == owner
            calls.append(i)
            field[0].fill(speed)
            yield field

    mask = np.zeros(shape, bool)
    mask[1:-1, 8:15, :] = True
    stream = series.map(frames(), prefetch=prefetch, mask=mask, mode="direct")
    assert not calls
    first = next(stream)
    assert len(calls) == (1 if prefetch == "none" else 2)
    results = [first, *stream]
    field[0].fill(0)
    series.reset()
    assert len(results) == len(speeds)
    for speed, result in zip(speeds, results):
        code = {1: 219 * 256 + 7, -1: 7 * 256 + 219, 0: 0}[speed]
        assert np.all(result.packed[mask] == code)
        assert not result.packed[~mask].any()
    assert list(series.map([], prefetch=prefetch)) == []


@pytest.mark.parametrize("prefetch", ["read", "prepare"])
def test_early_close_and_reentrant_calls(backend, prefetch):
    shape = (19, 31)
    series = sr.Series(channel(shape), backend=backend)
    positive = uniform(shape, 1)
    with closing(series.map([positive] * 4, prefetch=prefetch)) as it:
        first = next(it)
        with pytest.raises(RuntimeError, match="already in use"):
            series.reset()
        with pytest.raises(RuntimeError, match="already in use"):
            series.connect(positive)
    series.reset()
    next_map = series.connect(uniform(shape, -1))
    assert first.forward[5, 5] == 7
    assert next_map.forward[5, 5] == 219


@pytest.mark.parametrize("prefetch", ["none", "read", "prepare"])
@pytest.mark.parametrize("cause", ["reader", "shape"])
def test_failed_input_keeps_earlier_answer(backend, cause, prefetch):
    shape = (17, 18)
    series = sr.Series(channel(shape), backend=backend)

    def frames():
        yield uniform(shape, 1)
        if cause == "reader":
            raise OSError("could not read frame")
        yield uniform((14, 19), 1)

    it = series.map(frames(), prefetch=prefetch)
    first = next(it)
    with pytest.raises(OSError if cause == "reader" else ValueError):
        next(it)
    assert series.connect(uniform(shape, -1)).forward[5, 5] == 219
    assert first.forward[5, 5] == 7


def test_series_validation(backend):
    with pytest.raises(ValueError, match="grid"):
        sr.Series(np.ones(4, np.uint8), backend=backend)
    with pytest.raises(ValueError, match="dimension"):
        sr.Series(np.ones((3, 1), np.uint8), backend=backend)
    with pytest.raises(TypeError, match="integer"):
        sr.Series(np.zeros((4, 4)), backend=backend)
    with pytest.raises(ValueError, match="255"):
        sr.Series(np.full((4, 4), -1), backend=backend)
    series = sr.Series(channel((9, 11)), backend=backend)
    field = uniform((9, 11), 1)
    with pytest.raises(ValueError, match="prefetch"):
        list(series.map([field], prefetch="later"))
    with pytest.raises(ValueError, match="mask"):
        list(series.map([field], mask=np.ones((11, 9), bool)))
    with pytest.raises(ValueError, match="shape"):
        series.connect(uniform((9, 13), 1))
    with pytest.raises(ValueError, match="mode"):
        series.connect(field, mode="later")
    assert series.connect(field).forward[4, 3] == 7


@pytest.mark.skipif(not sr.cuda_devices(), reason="requires CUDA")
def test_half_scale_change_and_failed_upload():
    shape = (25, 13)
    series = sr.Series(channel(shape), backend="cuda", storage="float16", min_speed=1e-15)
    for speed in [1e-12, -1e12, 1e-13, -1e-13, 1e12]:
        result = series.connect(uniform(shape, speed))
        assert result.storage == "float16"
        assert np.all(result.forward[1:-1] == (7 if speed > 0 else 219))
    mixed = uniform(shape, 1e-12)
    mixed[0][3] = 1e12
    with pytest.raises(ValueError, match="float16.*active"):
        series.connect(mixed)
    assert np.all(series.connect(uniform(shape, -1)).forward[1:-1] == 219)


@pytest.mark.parametrize("prefetch", ["read", "prepare"])
def test_busy_series_does_not_consume_another_reader(backend, prefetch):
    shape = (25, 16)
    series = sr.Series(channel(shape), backend=backend)
    field = uniform(shape, 1)
    seen = []

    def incoming():
        seen.append(1)
        yield field

    with closing(series.map([field, field], prefetch=prefetch)) as active:
        next(active)
        with pytest.raises(RuntimeError, match="already in use"):
            next(series.map(incoming(), prefetch=prefetch))
        assert not seen
    assert next(series.map(incoming(), prefetch=prefetch)).forward[8, 4] == 7
    assert seen == [1]


@pytest.mark.parametrize("prefetch", ["read", "prepare"])
def test_mask_can_change_in_reader_after_first_snapshot(backend, prefetch):
    shape = (23, 31, 21)
    series = sr.Series(channel(shape), backend=backend)
    field = uniform(shape, 1, order="F")
    mask = np.zeros(shape, np.uint8, order="F")
    mask[5, 3:15] = 1
    subset = mask != 0

    def incoming():
        yield field
        mask.fill(0)
        yield field
        yield field

    for result in series.map(incoming(), prefetch=prefetch, mask=mask):
        assert np.all(result.packed[subset] == 219 * 256 + 7)
        assert not result.packed[~subset].any()


@pytest.mark.parametrize("ndim", [2, 3])
def test_internal_walls_after_multiple_frames(backend, ndim):
    # Different terminal IDs on each side, including the maximum ID.
    # The free cells adjacent to an isolated wall need a guard in every frame.
    shape = (75, 31, 27)[:ndim]
    tags = channel(shape)
    tags[32, 2::3] = 255
    tags[52, 1::3] = 43
    series = sr.Series(tags, backend=backend, min_speed=0.1)
    left = np.zeros(shape, np.uint16)
    right = np.zeros(shape, np.uint16)
    for i in range(shape[0]):
        left[i] = np.where(tags[i], tags[i], left[i - 1])
        j = shape[0] - i - 1
        right[j] = np.where(tags[j], tags[j], right[(j + 1) % shape[0]])
    static = tags.astype(np.uint16) * 257
    for speed in (0.0, 1.0, 0.01, -2.0, np.nan, 0.0, 1.0):
        result = series.connect(uniform(shape, speed), mode="direct", step=0.375)
        if speed > 0.1:
            answer = right | (left << 8)
        elif speed < -0.1:
            answer = left | (right << 8)
        else:
            answer = static
        assert np.array_equal(result.packed, answer)


@pytest.mark.skipif(not sr.cuda_devices(), reason="requires CUDA")
@pytest.mark.parametrize("prefetch", ["none", "read", "prepare"])
def test_failed_frame_is_reported_in_order(prefetch):
    shape = (29, 17)
    series = sr.Series(channel(shape), backend="cuda", storage="float16")
    valid = uniform(shape, 1e-12)
    invalid = uniform(shape, 1e-12)
    invalid[0][15] = 1e12
    stream = series.map([valid, valid, invalid], prefetch=prefetch)
    assert next(stream).forward[2, 3] == 7
    assert next(stream).backward[2, 3] == 219
    with pytest.raises(ValueError, match="float16.*active"):
        next(stream)
    assert series.connect(uniform(shape, -1)).forward[2, 3] == 219


@pytest.mark.parametrize("shape", [(257, 315), (37, 47, 53), (32, 64, 64), (2, 1749, 23)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_mixed_storage_orders_preserve_labels_and_masks(backend, order, shape):
    # All starts are terminal. No rounding or streamline integration enters
    # this comparison of the byte maps before and after a layout conversion.
    rng = np.random.default_rng(742)
    other = "F" if order == "C" else "C"
    values = np.array(rng.integers(1, 256, shape, np.uint8), order=other)
    keep = np.array(rng.random(shape) < 0.47, order=other)
    field = uniform(shape, 1, order)
    expected = values.astype(np.uint16) * 257 * keep
    tracer = sr.Tracer(field, values, threads=3, backend=backend)
    result = tracer.connect(mask=keep)
    assert np.array_equal(result.packed, expected)
    series = sr.Series(values, threads=3, backend=backend)
    results = series.map([field, field], prefetch="prepare", mask=keep)
    for trial in results:
        assert np.array_equal(trial.packed, expected)
        assert not np.any(trial.boundary(mask=~keep))


@pytest.mark.skipif(not sr.cuda_devices(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(3, 5, 32771), (2053, 2053)])
@pytest.mark.parametrize("storage", ["float32", "float16"])
def test_guard_reuse_linear_memory_and_multiple_upload_tiles(shape, storage):
    # The first shape exceeds texture limits. In the second grid a tile
    # ends in the interior of a row. Every row starts a short path next
    # to a terminal, including rows in the partial tile.
    tags = np.zeros(shape, np.uint8)
    tags[..., 0] = 225
    tags[..., -1] = 33
    tags[..., shape[-1] // 2] = 144
    mask = np.zeros(shape, bool)
    mask[..., [1, -2, shape[-1] // 2 - 1]] = True
    zero = np.broadcast_to(np.float32(0), shape)
    s = sr.Series(tags, backend="cuda", storage=storage, threads=2)
    for v in (0.125, 0.0, -2048.0, 2.0):
        moving = np.broadcast_to(np.float32(v), shape)
        field = (zero,) * (len(shape) - 1) + (moving,)
        result = s.connect(field, mask=mask, mode="direct", step=0.375, max_steps=2)
        if v == 0:
            assert not result.packed.any()
        else:
            along, opposite = (
                (result.forward, result.backward) if v > 0 else (result.backward, result.forward)
            )
            assert np.all(opposite[..., 1] == 225)
            assert np.all(along[..., -2] == 33)
            assert np.all(along[..., shape[-1] // 2 - 1] == 144)
            assert not result.packed[~mask].any()


def test_consumption_overlaps_next_prepared_solve(backend, monkeypatch):
    from threading import Event

    shape = (81, 19)
    series = sr.Series(channel(shape), backend=backend)
    original = series._solve
    started = Event()
    release = Event()
    calls = 0

    def solve(opts):
        nonlocal calls
        calls += 1
        if calls == 2:
            started.set()
            if not release.wait(10):
                raise TimeoutError("consumer did not release the second solve")
        return original(opts)

    monkeypatch.setattr(series, "_solve", solve)
    data = [uniform(shape, sign) for sign in (1, -1, 1)]
    with closing(series.map(data, prefetch="prepare")) as results:
        first = next(results)
        try:
            assert started.wait(10)
            assert first.forward[9, 0] == 7
            with pytest.raises(RuntimeError, match="in use"):
                series.reset()
        finally:
            release.set()
        second = next(results)
        assert second.forward[9, 0] == 219
    assert calls == 3
    assert series.connect(data[0]).forward[9, 0] == 7


def test_prepared_solve_error_precedes_reader_error(monkeypatch):
    shape = (11, 17)
    series = sr.Series(channel(shape), backend="cpu")
    original = series._solve
    calls = 0

    def solve(opts):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("second solve")
        return original(opts)

    def fields():
        yield uniform(shape, 1)
        yield uniform(shape, -1)
        raise OSError("third field")

    monkeypatch.setattr(series, "_solve", solve)
    it = series.map(fields(), prefetch="prepare")
    assert next(it).forward[2, 9] == 7
    with pytest.raises(ValueError, match="second solve"):
        next(it)
    series.reset()
