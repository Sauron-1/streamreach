"""Size, scheduling and memory checks independent of streamline accuracy."""

import numpy as np
import pytest
import streamreach as sr


@pytest.mark.parametrize("ndim", [2, 3])
def test_irregular_grids(backend, ndim):
    rng = np.random.default_rng(4521)
    for i in range(16):
        shape = tuple(rng.integers(2, 42, size=ndim))
        f = rng.normal(size=shape + (ndim,)).astype(np.float32)
        if i % 4 == 1:
            # Stagnation on the lower edge and very steep turning at the
            # next cell exercise clamped interpolation and predictor restarts.
            f[0] = 0
            f[1] = -100
        labels = np.zeros(shape, np.uint8)
        labels[rng.random(shape) < 0.025] = 35
        labels[(-1,) * ndim] = 243
        labels[(0,) * ndim] = 1
        selection = np.ones(shape, bool)
        if i % 2:
            selection = rng.random(shape) > 0.3
        tracer = sr.Tracer(f, labels, backend=backend, threads=3)
        for mode, h, k in [("balanced", 1.0, 2), ("fast", 0.81, 8), ("direct", 0.57, 0)]:
            result = tracer.connect(
                mask=selection, mode=mode, max_steps=121, step=h, reuse=k, outside=98
            )
            terminals = (labels != 0) & selection
            assert not result.packed[~selection].any()
            assert np.array_equal(result.forward[terminals], labels[terminals])
            assert np.array_equal(result.backward[terminals], labels[terminals])
            allowed = [0, 1, 35, 98, 243]
            assert np.isin(result.forward, allowed).all()
            assert np.isin(result.backward, allowed).all()
            assert result.integrations <= 2 * int((selection & (labels == 0)).sum())


@pytest.mark.skipif(sr.cuda_devices() == 0, reason="requires CUDA")
def test_cuda_upload_crosses_a_partial_row():
    # The 4 Mi-node transfer boundary splits one row. Exercise that split
    # with a zero stride along each row and a negative row stride.
    shape = (2053, 2053)
    u = np.zeros((1, 1), np.float32)
    v = np.where(np.arange(shape[0]) % 5, 1.0, -1.0).astype(np.float32)[::-1, None]
    field = (np.broadcast_to(u, shape), np.broadcast_to(v, shape))
    labels = np.zeros(shape, np.uint8)
    labels[:, 0], labels[:, -1] = 3, 79
    mask = np.zeros(shape, bool)
    mask[:, 1] = mask[:, -2] = True
    result = sr.connect(
        field, labels, mask=mask, mode="direct", step=0.4, max_steps=2, backend="cuda", threads=3
    )
    right = v[:, 0] > 0
    assert np.array_equal(result.forward[:, 1], np.where(right, 0, 3))
    assert np.array_equal(result.backward[:, 1], np.where(right, 3, 0))
    assert np.array_equal(result.forward[:, -2], np.where(right, 79, 0))
    assert np.array_equal(result.backward[:, -2], np.where(right, 0, 79))
    assert result.integrations == 4 * shape[0]


@pytest.mark.skipif(sr.cuda_devices() == 0, reason="requires CUDA")
@pytest.mark.parametrize("shape", [(524309, 5), (3, 5, 32771)])
@pytest.mark.parametrize("storage", ["float32", "float16"])
def test_cuda_long_thin_channel(shape, storage):
    # Exceed the texture limits. In 2D the usual block grid would also
    # need more than 65,535 blocks along the second CUDA axis.
    longest = int(np.argmax(shape))
    axes = [1] * len(shape)
    axes[longest] = shape[longest]
    direction = np.arange(shape[longest]).reshape(axes) < shape[longest] // 2
    flow = np.zeros((*shape, len(shape)), np.float32)
    flow[..., 1] = np.where(direction, 1, -1)
    labels = np.zeros(shape, np.uint8)
    labels[:, 0], labels[:, -1] = 21, 120

    tracer = sr.Tracer(flow, labels, backend="cuda", storage=storage, threads=3)
    for mode in ("balanced", "direct"):
        result = tracer.connect(mode=mode, max_steps=24)
        if mode == "balanced":
            assert result.stride == 2
        assert np.all(result.forward[:, 1:-1] == np.where(direction, 120, 21))
        assert np.all(result.backward[:, 1:-1] == np.where(direction, 21, 120))
        assert np.all(result.packed[:, 0] == 21 * 257)
        assert np.all(result.packed[:, -1] == 120 * 257)


@pytest.mark.skipif(sr.cuda_devices() == 0, reason="requires CUDA")
def test_cuda_mixed_broadcast_and_dense_across_tiles():
    # A compact 2D profile must stay in place while the contiguous
    # component refreshes its part of the staging buffer in the final tile.
    shape = (179, 193, 127)
    assert np.prod(shape) > 2**22
    i, j = np.ogrid[: shape[0], : shape[1]]
    positive = (i + 2 * j) % 3 != 0
    profile = np.where(positive, 1, -1).astype(np.float32)[..., None]
    zero = np.broadcast_to(np.float32(0), shape)
    full = np.zeros(shape, np.float32)
    field = zero, full, np.broadcast_to(profile, shape)
    labels = np.zeros(shape, np.uint8)
    labels[..., 0], labels[..., -1] = 7, 209
    mask = np.zeros(shape, bool)
    mask[..., 1] = mask[..., -2] = True
    result = sr.connect(field, labels, mask=mask, backend="cuda", mode="direct", max_steps=4)
    assert np.array_equal(result.forward[..., -2], np.where(positive, 209, 0))
    assert np.array_equal(result.backward[..., -2], np.where(positive, 0, 209))
    assert np.array_equal(result.forward[..., 1], np.where(positive, 0, 7))
    assert np.array_equal(result.backward[..., 1], np.where(positive, 7, 0))
