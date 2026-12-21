"""CUDA field quantization. Ray positions and increments stay in float32."""

import numpy as np
import pytest
import streamreach as sr
from cases import GENERATORS


@pytest.mark.parametrize("storage", ["bfloat16", "float16", 16, None])
def test_invalid_cpu_storage(storage):
    a = np.zeros((8, 9), np.float32)
    with pytest.raises(ValueError, match="storage"):
        sr.Tracer((a, a), a.astype(np.uint8), backend="cpu", storage=storage)


cuda = pytest.mark.skipif(not sr.cuda_devices(), reason="requires CUDA")


@cuda
@pytest.mark.parametrize("magnitude", [1e-14, 0.37, 1e14])
@pytest.mark.parametrize("layout", ["stack", "reversed", "broadcast"])
def test_global_scale_and_threshold(magnitude, layout):
    # The moving rows have speeds well separated from the threshold in
    # index units. Two velocity scales require a large rescaling either way.
    shape = (73, 81)
    scale = np.float32(magnitude)
    low = np.arange(shape[0]) % 3 == 0
    direction = np.where(np.arange(shape[0]) % 2 == 0, 1, -1)
    values = np.where(low, 0.01, 2.0).astype(np.float32) * direction.astype(np.float32)
    values *= scale
    zero = np.broadcast_to(np.float32(0), shape)
    v = np.broadcast_to(values[:, None], shape)
    field = (zero, v)
    if layout == "stack":
        field = np.stack(field, axis=-1)
    if layout == "reversed":
        field = zero, np.ascontiguousarray(v[::-1])[::-1]
    tags = np.zeros(shape, np.uint8)
    tags[:, 0], tags[:, -1] = 5, 199
    tracer = sr.Tracer(
        field,
        tags,
        backend="cuda",
        storage="float16",
        spacing=(1, -2),
        min_speed=0.1 * magnitude,
        threads=3,
    )
    for mode in ("balanced", "direct"):
        r = tracer.connect(mode=mode)
        assert tracer.storage == r.storage == "float16"
        forward = np.where(low, 0, np.where(direction > 0, 5, 199))
        backward = np.where(low, 0, np.where(direction > 0, 199, 5))
        assert np.all(r.forward[:, 1:-1] == forward[:, None])
        assert np.all(r.backward[:, 1:-1] == backward[:, None])
        assert np.all(r.packed[:, 0] == 5 * 257)
        assert np.all(r.packed[:, -1] == 199 * 257)


@cuda
def test_too_wide_for_half():
    flow = np.full((79, 13), 1e-12, np.float32)
    flow[-1] = 1e12
    zero = np.zeros_like(flow)
    tags = np.zeros_like(flow, dtype=np.uint8)
    with pytest.raises(ValueError, match="float16.*active"):
        sr.Tracer((flow, zero), tags, storage="float16", backend="cuda")
    # A failed snapshot must leave the device usable.
    r = sr.connect((flow, zero), tags, outside=2, backend="cuda", mode="direct")
    assert r.storage == "float32"
    assert np.all(r.packed == 0x0202)


@cuda
def test_invalid_velocities_before_half_conversion():
    flow = np.ones((31, 21), np.float32)
    flow[:, 5:10] = [np.nan, np.inf, 1e24, -np.inf, 0]
    tags = np.zeros_like(flow, dtype=np.uint8)
    r = sr.connect(
        (flow, np.zeros_like(flow)),
        tags,
        outside=255,
        storage="float16",
        backend="cuda",
        mode="direct",
    )
    assert np.all(r.packed[:, 5:10] == 0)
    assert np.all(r.packed[:, :5] == 65535)
    assert np.all(r.packed[:, 10:] == 65535)


@cuda
@pytest.mark.parametrize("name", ["saddle", "tilted", "dipole_uniform", "helix"])
def test_quantized_analytic(name):
    case = GENERATORS[name](81)
    ids = np.nonzero(case.labels == 0)
    ref, interior = case.exact(ids)
    for mode in ["fast", "balanced", "refined", "direct"]:
        result = sr.connect(
            case.field, case.labels, mode=mode, backend="cuda", storage="float16", threads=2
        )
        disagreement = result.packed[ids] != ref
        # Discrete walls, interpolation and coordinate quantization can
        # shift individual grazing rays. Bound the fraction and separately
        # check a subset away from the surfaces.
        assert disagreement.mean() < 0.015
        assert disagreement[interior].mean() < 0.003
