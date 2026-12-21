import numpy as np
import pytest
import streamreach as sr


def sample():
    z = np.zeros((8, 9), np.float32)
    return (z, z), z.astype(np.uint8)


def test_discovery():
    assert isinstance(sr.with_cuda, bool)
    assert sr.cuda_devices() >= 0
    expected = "cuda" if sr.cuda_devices() else "cpu"
    assert sr.connect(*sample()).backend == expected
    if not sr.with_cuda:
        assert sr.cuda_devices() == 0
    with pytest.raises(RuntimeError, match="CUDA device"):
        sr.Tracer(*sample(), backend="cuda", device=sr.cuda_devices())


@pytest.mark.parametrize(
    "options",
    [
        dict(backend="dummy"),
        dict(threads=-2),
        dict(threads=1.5),
        dict(device=-1),
        dict(min_speed=-1.0),
        dict(min_speed=np.inf),
        dict(min_speed=np.nan),
        dict(spacing=0),
        dict(spacing=(1, 2, 3)),
        dict(spacing=np.inf),
        dict(spacing=np.nan),
        dict(spacing=np.array([1, 1j])),
        dict(spacing=1e-50),
        dict(axes=([1] * 8, range(9))),
        dict(axes=(range(8), range(10))),
        dict(axes=(range(8),)),
        dict(axes=(range(8), range(9)), spacing=1),
        dict(axes=(range(8), np.full(9, np.inf))),
        dict(stride=3),
        dict(stride=0),
        dict(stride=2**23),
        dict(stride=False),
        dict(max_steps=-2),
        dict(max_steps=0),
        dict(max_steps=1.1),
        dict(step=0),
        dict(step=np.nan),
        dict(step=1.01),
        dict(step=1j),
        dict(outside=256),
        dict(outside=-1),
        dict(reuse=-2),
        dict(reuse=7),
        dict(mode="unknown"),
        dict(mode="direct", reuse=8),
        dict(mode="direct", stride=2),
        dict(mask=np.zeros((8, 9))),
        dict(mask=np.ones((7, 9), bool)),
    ],
)
def test_invalid_options(options):
    with pytest.raises((ValueError, TypeError)):
        sr.connect(*sample(), **{"backend": "cpu", **options})


def test_invalid_field_or_labels():
    (x, y), tags = sample()
    for field in ((x,), (x, y, x), (x, y.T), (x.astype(complex), y), np.stack([x, y])):
        with pytest.raises((TypeError, ValueError)):
            sr.Tracer(field, tags, backend="cpu")
    with pytest.raises(ValueError):
        sr.Tracer((x[:1], y[:1]), tags[:1])
    for labels in (x, tags.T, tags.astype(int) - 1, tags.astype(int) + 256):
        with pytest.raises((TypeError, ValueError)):
            sr.Tracer((x, y), labels)
    with pytest.raises(ValueError):
        sr.connect((x, y), tags, backend="cpu").hits(0)


def test_initial_lattice_work_budget():
    # First lattice includes a short last interval when needed.
    assert sr._initial_stride((309, 275, 275), 8) == 8
    assert sr._initial_stride((617, 549, 549), 8) == 16
    assert sr._initial_stride((768,) * 3, 8) == 32
    assert sr._initial_stride((8193,) * 3, 8) == 32
    assert sr._initial_stride((8193,) * 3, 1) == 1
    assert sr._initial_stride((2041, 2041), 8) == 8
    assert sr._initial_stride((2041, 2042), 8) == 16


@pytest.mark.parametrize(
    "mode,step,interval",
    [
        ("balanced", None, 32),
        ("refined", None, 256),
        ("refined", 0.125, 128),
        ("fast", None, 16),
        ("direct", None, 0),
        ("balanced", 1.0, 16),
        ("balanced", 0.5, 32),
        ("balanced", 0.25, 64),
        ("fast", 0.125, 128),
        ("balanced", 0.0625, 256),
        ("direct", 0.125, 0),
    ],
)
def test_downstream_distance(backend, mode, step, interval):
    tags = np.zeros((19, 14), np.uint8)
    tags[0], tags[-1] = 1, 2
    tracer = sr.Tracer((np.ones_like(tags), np.zeros_like(tags)), tags, backend=backend)
    result = tracer.connect(mode=mode, step=step)
    assert result.reuse == interval
    assert result.max_steps == int(np.ceil(4096 / result.step))
    assert np.all(result.packed[1:-1] == 0x0102)
    assert tracer.connect(stride=1, reuse=32).reuse == 0
    assert tracer.connect(reuse=4).reuse == 4
