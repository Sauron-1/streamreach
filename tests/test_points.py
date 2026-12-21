"""Independent traces requested by coordinate, with compact results."""

import numpy as np
import pytest
import streamreach as sr
from cases import tilted


@pytest.mark.parametrize("shape", [(31, 9), (21, 13, 17)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_point_order_and_duplicates(backend, shape, order):
    field = [np.zeros(shape, dtype=np.float32, order=order) for _ in shape]
    field[0].fill(1.0)
    labels = np.zeros(shape, np.uint8, order=order)
    labels[0] = 2
    # A different answer for each column helps catch a transposed index.
    ids = (np.arange(labels[0].size).reshape(shape[1:]) + 3).astype(np.uint8)
    labels[-1] = ids
    tracer = sr.Tracer(field, labels, backend=backend, threads=3)
    rng = np.random.default_rng(789)
    seeds = rng.integers(0, shape, size=(2003, len(shape)), dtype=np.int32)[::-2]
    seeds[3:5] = seeds[0]
    selected = tuple(seeds.T)
    terminal = labels[selected]
    wanted = np.where(terminal, terminal, ids[selected[1:]])
    answer = tracer.connect_points(seeds)
    assert answer.backend == backend
    assert answer.packed.shape == (len(seeds),)
    assert answer.stride == 1 and answer.reuse == 0
    assert answer.integrations == 2 * int(np.count_nonzero(terminal == 0))
    assert np.shares_memory(answer.forward, answer.packed)
    assert np.array_equal(answer.forward, wanted)
    assert np.array_equal(answer.backward, np.where(terminal, terminal, 2))
    assert answer.resolved.all()
    assert answer.hits(2).dtype == np.uint8
    hits = np.where(seeds[:, 0] == 0, 2, np.where(seeds[:, 0] == shape[0] - 1, 0, 1))
    assert np.array_equal(answer.hits(2), hits)
    # The same snapshot serves a dense solve and subsequent compact queries.
    full = tracer.connect(mode="direct")
    assert np.array_equal(answer.packed, full.packed[selected])
    assert np.array_equal(tracer.connect_points(seeds[:3].tolist()).packed, answer.packed[:3])
    with pytest.raises(ValueError, match="dense"):
        answer.boundary()


def test_point_accuracy_and_budget(backend):
    case = tilted(53)
    ijk = np.argwhere(case.labels == 0)[::23]
    tr = sr.Tracer(case.field, case.labels, backend=backend, threads=2)
    expected, interior = case.exact(tuple(ijk.T))
    out = tr.connect_points(ijk, step=0.3125)
    # Both intersection times differ by more than one grid-time unit
    # in the interior, well away from ties in this 53-cubed box.
    assert np.array_equal(out.packed[interior], expected[interior])
    assert np.mean(out.packed != expected) < 0.002
    short = tr.connect_points([[15, 18, 23]], max_steps=1)
    assert not short.resolved.item()
    assert short.integrations == 2
    empty = tr.connect_points(np.empty((0, 3), np.uint32))
    assert not empty.packed.size and empty.integrations == 0
    assert not empty.forward.size and not empty.backward.size
    assert not empty.resolved.size and not empty.hits(1).size


def test_unlabeled_box(backend):
    shape = (613, 8)
    u, v = np.zeros(shape, np.float32), np.ones(shape, np.float32)
    v[23] = 0.0
    tr = sr.Tracer([u, v], np.zeros(shape, np.uint8), backend=backend, threads=2)
    seeds = [[33, 6], [23, 2]]
    for answer in (tr.connect(), tr.connect(mode="direct"), tr.connect_points(seeds)):
        assert not answer.packed.any()
        assert answer.integrations == 0
    answer = tr.connect_points(seeds, outside=255)
    assert answer.packed.tolist() == [65535, 0]
    assert answer.integrations == 2
    assert tr.connect_points(seeds, outside=1, step=1, max_steps=2).packed.tolist() == [1, 0]


def test_invalid_seeds():
    tags = np.zeros((7, 9), np.uint8)
    tr = sr.Tracer([tags, tags], tags, backend="cpu")
    for seeds in ([[1.0, 2.0]], [True, False], [[1]], [[1, 2, 3]], [[-1, 3]], [[7, 8]], [[1, 9]]):
        with pytest.raises((ValueError, TypeError)):
            tr.connect_points(seeds)
    for kw in ({"step": 0}, {"step": np.inf}, {"max_steps": 0}, {"outside": -1}):
        with pytest.raises((ValueError, TypeError)):
            tr.connect_points([[1, 2]], **kw)


@pytest.mark.skipif(not sr.cuda_devices(), reason="requires CUDA")
def test_sparse_long_axis_half_storage():
    shape = (524309, 3)
    values = np.ones(shape, np.float32)
    tags = np.zeros(shape, np.uint8)
    tags[:, 0], tags[:, 2] = 11, 12
    tr = sr.Tracer((values * 0, values), tags, backend="cuda", storage="float16", threads=3)
    seeds = np.array([[0, 1], [524308, 1], [500000, 0]], np.uint64)
    answer = tr.connect_points(seeds)
    assert answer.storage == "float16"
    assert answer.packed.tolist() == [0x0B0C, 0x0B0C, 0x0B0B]
