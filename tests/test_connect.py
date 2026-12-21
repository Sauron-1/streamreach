from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import streamreach as sr


def channel(shape, axis=0, lo=7, hi=255, order="C"):
    field = [np.zeros(shape, np.float32, order=order) for _ in shape]
    field[axis].fill(1.0)
    labels = np.zeros(shape, np.uint8, order=order)
    slabs = labels.swapaxes(0, axis)
    slabs[0] = lo
    slabs[-1] = hi
    return field, labels


@pytest.mark.parametrize(
    "shape,axis",
    [
        ((2, 7), 1),
        ((6, 2), 0),
        ((17, 16), 0),
        ((17, 29), 1),
        ((13, 18, 11), 0),
        ((9, 35, 7), 1),
        ((7, 22, 40), 2),
        ((2, 4, 583), 2),
        ((11, 2, 8), 0),
    ],
)
@pytest.mark.parametrize("order", ["C", "F"])
def test_uniform_channel(backend, shape, axis, order):
    field, labels = channel(shape, axis, order=order)
    tracer = sr.Tracer(field, labels, backend=backend, threads=2)
    for mode in ["fast", "balanced", "refined", "direct"]:
        answer = tracer.connect(mode=mode)
        assert answer.backend == backend
        assert answer.packed.shape == shape
        assert answer.packed.dtype == np.uint16
        assert answer.forward.dtype == answer.backward.dtype == np.uint8
        assert np.shares_memory(answer.packed, answer.forward)
        assert np.shares_memory(answer.packed, answer.backward)
        # A straight flow and two complete terminal planes have no
        # sensitivity to the order of floating-point operations.
        free = labels == 0
        assert np.all(answer.backward[free] == 7)
        assert np.all(answer.forward[free] == 255)
        assert np.all(answer.packed[free] == 7 * 256 + 255)
        assert np.all(answer.packed[~free] == labels[~free].astype(np.uint16) * 257)
        assert answer.resolved.all()
        assert np.all(answer.hits(7)[free] == 1)
        assert np.all(answer.hits(255)[labels == 255] == 2)
        if mode == "direct":
            assert answer.stride == 1
            assert answer.integrations == 2 * int(free.sum())


def test_snapshot_and_mask(backend):
    field, labels = channel((21, 13, 27), axis=1, lo=3, hi=44)
    # Strided stacked input. Snapshot should remain valid after mutation.
    stacked = np.stack(field, axis=-1)[::2, :, ::2]
    slabs = labels[::2, :, ::2].astype(np.int32)
    tracer = sr.Tracer(stacked, slabs, backend=backend, threads=2)
    stacked.fill(0)
    slabs.fill(0)
    mask = np.zeros(slabs.shape, np.int16)
    mask[::2, 1::3, 1::2] = -256
    mask[:, -1] = 0
    result = tracer.connect(mask=mask)
    # A mask on a target skips that output without removing the target.
    assert np.all(result.packed[mask != 0] == (3 << 8) | 44)
    assert np.all(result.packed[mask == 0] == 0)
    assert not tracer.connect(mask=np.zeros_like(mask)).packed.any()
    assert tracer.connect().resolved.all()
    assert np.all(result.packed[mask == 0] == 0)


def test_concurrent_solves(backend):
    shape = (31, 25, 15)
    field, tags = channel(shape)
    tags[-1] = 0
    tracer = sr.Tracer(field, tags, backend=backend, threads=2)

    def one(label):
        mask = np.zeros(shape, bool)
        mask[2:-2, :, label % 3 :: 3] = True
        result = tracer.connect(mask=mask, outside=label, reuse=4)
        assert np.all(result.packed[mask] == (7 << 8) | label)
        assert not result.packed[~mask].any()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one, [101, 202, 109, 73]))


@pytest.mark.parametrize("order", ["C", "F"])
def test_physical_axes_and_direction(backend, order):
    x = np.linspace(-1, 1, 33) ** 3
    y = np.linspace(5, 3, 25)
    u, v = np.meshgrid(np.gradient(x), -0.4 * np.gradient(y), indexing="ij")
    a, b = (np.array(c, order=order) for c in (u, v))
    tags = np.zeros(a.shape, np.uint8)
    tags[0] = 11
    tags[-1] = 12
    tags[:, 0] = 13
    tags[:, -1] = 14
    for sign, expected in [(1, (11, 12)), (-1, (12, 11))]:
        ans = sr.connect((sign * a, sign * b), tags, axes=(x, y), mode="direct", backend=backend)
        assert (ans.backward[16, 12], ans.forward[16, 12]) == expected
    # With a negative axis spacing the physical direction is reversed.
    a = np.ones_like(u)
    b = np.full_like(v, 0.5)
    ans = sr.connect((a, b), tags, spacing=(-2, 0.25), mode="direct", backend=backend)
    assert (ans.backward[16, 12], ans.forward[16, 12]) == (13, 14)


def test_budget_and_exterior(backend):
    field, tags = channel((39, 16))
    tags[-1] = 0
    tracer = sr.Tracer(field, tags, backend=backend)
    short = tracer.connect(mode="direct", step=0.75, max_steps=4, outside=25)
    assert not short.packed[19].any()
    assert (short.backward[2] == 7).all() and not short.forward[2].any()
    unmarked = tracer.connect(mode="direct")
    assert np.all(unmarked.backward[1:] == 7)
    assert not unmarked.forward[1:].any()
    marked = tracer.connect(outside=25)
    assert np.all(marked.forward[1:] == 25)
    assert marked.resolved.all()


def test_zero_invalid_and_threshold(backend):
    field, tags = channel((19, 17), lo=5, hi=8)
    field[0][:, 2] = np.nan
    field[0][:, 3] = np.inf
    field[0][:, 4] = 0
    field[0][:, 5] = 0.05
    field[0][:, 6] = 1.0e-30
    field[0][:, 7] = 1.0e30
    result = sr.connect(field, tags, min_speed=0.1, backend=backend, mode="direct")
    assert not result.packed[1:-1, 2:8].any()
    assert np.all(result.packed[1:-1, 10] == 5 * 256 + 8)
    assert np.all(result.packed[0] == 5 * 257)
    assert np.all(result.packed[-1] == 8 * 257)
    null = sr.connect((np.zeros_like(tags),) * 2, tags.astype(bool), backend=backend)
    assert not null.packed[1:-1].any()
    assert null.integrations == 0
    assert np.all(null.hits(1)[0] == 2)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("sign", [1, -1])
def test_ordered_chord_crossings(backend, dim, sign):
    # Several voxel planes are crossed in one step. All component magnitudes
    # exceed .5 after normalization and the crossing times are well separated.
    velocity = [0.8, 0.6] if dim == 2 else [0.64, 0.57, 0.51]
    tags = np.zeros((7,) * dim, np.uint8)
    field = [np.full_like(tags, sign * u, dtype=np.float32) for u in velocity]
    seed = (3,) * dim
    intermediate = (3 + sign,) * (dim - 1) + (3,)
    diagonal = (3 + sign,) * dim
    tags[intermediate] = 19
    tags[diagonal] = 29
    result = sr.connect(field, tags, backend=backend, step=1, mode="direct")
    assert result.forward[seed] == 19


def test_partial_intervals_and_max_labels(backend):
    shape = (34, 27, 18)
    d = np.indices(shape, dtype=np.int32)
    # No integrations. Each coarse or fine grid index must be visited once,
    # including odd last nodes, regardless of the label byte pattern.
    labels = np.uint8(np.where((d[0] < 10) | (d[1] < 4), 255, 17))
    zero = np.zeros(shape, np.float32)
    result = sr.connect((zero,) * 3, labels, backend=backend, stride=8, threads=2)
    assert result.integrations == 0
    assert np.array_equal(result.backward, labels)
    assert np.array_equal(result.forward, labels)


def test_speedup_on_smooth_field(backend):
    field, labels = channel((67, 33, 31))
    tracer = sr.Tracer(field, labels, backend=backend, threads=2)
    dense = 2 * int((labels == 0).sum())
    for mode in ["fast", "balanced", "refined"]:
        result = tracer.connect(mode=mode, reuse=0)
        assert result.stride == 8
        assert result.integrations < dense // 3
        assert result.resolved.all()


@pytest.mark.parametrize("order", ["C", "F"])
def test_boundary_counts_and_order(backend, order):
    field, tags = channel((15, 41), axis=0, lo=1, hi=2, order=order)
    field[0][:, 20:] = -1
    tags[0, 31:] = 3
    selected = np.ones_like(tags)
    selected[:, 10] = 0
    r = sr.connect(field, tags, mask=selected, backend=backend, mode="direct", threads=2)
    # A direction reversal changes the ordered pair, leaving the number
    # of inner hits unchanged. A different cap changes both.
    expected = np.zeros_like(tags, dtype=bool)
    expected[1:-1, 30:32] = True
    assert np.array_equal(r.boundary(1, mask=tags == 0), expected)
    expected[1:-1, 19:21] = True
    assert np.array_equal(r.boundary(mask=tags == 0), expected)
    assert not r.boundary()[2:-2, 9:12].any()
    with pytest.raises(ValueError):
        r.boundary(mask=np.ones(41, bool))
    with pytest.raises(TypeError):
        r.boundary(mask=np.ones_like(tags, float))


@pytest.mark.parametrize("shape", [(17, 19), (13, 16, 23)])
@pytest.mark.parametrize("storage", ["C", "F", "strided", "broadcast", "unaligned"])
def test_component_storage(backend, shape, storage):
    # Parallel channels point in both directions. No streamline changes
    # channel, so every individual terminal ID is unambiguous.
    for axis in range(len(shape)):
        field, labels = channel(shape, axis, lo=3, hi=79)
        side = sum(i * i for d, i in enumerate(np.indices(shape)) if d != axis) % 3 == 0
        field[axis][side] = -2
        if storage in ("C", "F"):
            data = np.array(np.stack(field, axis=-1), order=storage)
        elif storage == "broadcast":
            data = [np.broadcast_to(np.take(v, [0], axis=axis), shape) for v in field]
        elif storage == "strided":
            data = []
            for i, v in enumerate(field):
                base = np.empty(tuple(2 * n for n in shape), np.float32)
                view = base[tuple(slice(None, None, -2 if d == i else 2) for d in range(v.ndim))]
                view[...] = v
                data.append(view)
        else:
            data = [
                np.ndarray(shape, np.float32, buffer=bytearray(v.nbytes + 1), offset=1)
                for v in field
            ]
            for dest, v in zip(data, field):
                dest[...] = v
        tracer = sr.Tracer(data, labels, backend=backend, threads=2)
        if isinstance(data, np.ndarray):
            data.fill(0)
        result = tracer.connect(mode="direct", step=0.5)
        free = labels == 0
        assert np.array_equal(result.forward[free], np.where(side[free], 3, 79))
        assert np.array_equal(result.backward[free], np.where(side[free], 79, 3))


def test_release_workspace(backend):
    shape = (67, 31, 23)
    field, tags = channel(shape)
    tracer = sr.Tracer(field, tags, backend=backend, threads=3)
    tracer.release_workspace()
    valid = tags == 0
    original = tracer.connect(mask=valid)
    assert original.stride > 1
    tracer.release_workspace()
    tracer.release_workspace()
    # Snapshot and earlier host maps survive releasing the device buffers.
    field[0].fill(0)
    tags.fill(0)
    pair = (7 << 8) | 255
    assert tracer.connect_points([[32, 0, 2]]).packed.item() == pair
    for result in (tracer.connect_columns(-1), tracer.connect(mode="direct"), tracer.connect()):
        assert np.all(result.packed[valid] == pair)
        assert np.all(result.packed[0] == 7 * 257)
        assert np.all(result.packed[-1] == 65535)
    tracer.release_workspace()
    assert np.all(original.packed[valid] == pair)
    assert not original.packed[~valid].any()


def test_release_during_solve(backend):
    shape = (59, 29, 23)
    field, tags = channel(shape)
    tags[-1] = 0
    tracer = sr.Tracer(field, tags, backend=backend, threads=2)

    def worker(code):
        if not code:
            tracer.release_workspace()
            return
        answer = tracer.connect(mask=tags == 0, outside=code)
        assert np.all(answer.packed[1:] == (7 << 8) | code)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker, [17, 0, 251, 0, 0, 32, 99, 0]))
