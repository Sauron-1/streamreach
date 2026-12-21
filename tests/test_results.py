"""Integer endpoint maps, compared to independent NumPy operations."""

import numpy as np
import pytest
import streamreach as sr


def reference_edges(values, valid):
    edges = np.zeros_like(valid)
    for d in range(valid.ndim):
        a = values.swapaxes(0, d)
        b = valid.swapaxes(0, d)
        dst = edges.swapaxes(0, d)
        change = (a[:-1] != a[1:]) & b[:-1] & b[1:]
        dst[:-1] |= change
        dst[1:] |= change
    return edges


@pytest.mark.parametrize("shape", [(2, 2), (13, 113), (29, 2, 5), (2, 9, 2), (57, 81, 39)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_map_extraction(shape, order):
    rng = np.random.default_rng(3518)
    labels = np.array([0, 0, 1, 2, 2, 3, 17, 255], np.uint16)
    f = rng.choice(labels, shape)
    b = rng.choice(labels, shape)
    pairs = np.array((b << 8) | f, order=order)
    answer = sr.Connections(pairs, 0, "cpu", 1, threads=3)
    known = (b != 0) & (f != 0)
    assert answer.resolved.dtype == np.bool_
    assert np.array_equal(answer.resolved, known)
    selected = rng.integers(-1, 2, shape, dtype=np.int16)
    for region in (None, 1, 2, 255):
        codes = pairs
        if region is not None:
            codes = np.uint8(f == region) + np.uint8(b == region)
            assert answer.hits(region).dtype == np.uint8
            assert np.array_equal(answer.hits(region), codes)
        for mask in (None, selected, selected.astype(bool, order="F"), selected[::-1]):
            valid = known if mask is None else known & (mask != 0)
            observed = answer.boundary(region, mask=mask)
            assert observed.dtype == np.bool_
            assert np.array_equal(observed, reference_edges(codes, valid))


def test_unknown_only_and_invalid_ids():
    r = sr.Connections(np.array([[255, 256], [0, 65535]], np.uint16), 0, "cpu", 1)
    assert r.resolved.sum() == 1
    assert not np.any(r.boundary())
    assert r.hits(255).sum() == 3
    for invalid in (0, -1, 256):
        with pytest.raises(ValueError):
            r.hits(invalid)
        with pytest.raises(ValueError):
            r.boundary(invalid)


@pytest.mark.parametrize("shape", [(0,), (1,), (91003,), (13, 2), (71, 57, 53)])
@pytest.mark.parametrize("order", ["C", "F"])
def test_class_transitions(shape, order):
    rng = np.random.default_rng(4783)
    labels = np.array([0, 0, 1, 2, 17, 255], dtype=np.uint16)

    def inputs(layout):
        a, b = rng.choice(labels, (2, *shape))
        pairs = np.array(a * 256 + b, order=layout)
        return a, b, sr.Connections(pairs, 0, "cpu", 1, threads=3)

    a, b, now = inputs(order)
    c, d, previous = inputs("F" if order == "C" else "C")
    selection = rng.integers(-1, 3, shape, dtype=np.int16)
    for region in (1, 255):
        current = np.where((a > 0) & (b > 0), 1 + (a == region) + (b == region), 0)
        past = np.where((c > 0) & (d > 0), 1 + (c == region) + (d == region), 0)
        for mask in (
            None,
            selection[::-1],
            np.array(selection, dtype=bool, order="C"),
            np.array(selection, dtype=np.uint8, order="F"),
            np.zeros(shape, bool),
        ):
            selected = np.ones(shape, bool) if mask is None else mask != 0
            bins = now.class_counts(region, mask=mask)
            table = now.class_counts(region, previous=previous, mask=mask)
            expected = np.bincount((past * 4 + current)[selected], minlength=16).reshape(4, 4)
            assert bins.dtype == table.dtype == np.int64
            assert np.array_equal(table, expected)
            assert np.array_equal(bins, table.sum(axis=0))
            assert np.array_equal(previous.class_counts(region, mask=mask), table.sum(axis=1))


def test_counts_require_compatible_maps():
    a = sr.Connections(np.zeros((3, 4), np.uint16), 0, "cpu", 1)
    b = sr.Connections(np.zeros((4, 3), np.uint16), 0, "cpu", 1)
    with pytest.raises(ValueError):
        a.class_counts(1, previous=b)
    with pytest.raises(TypeError):
        a.class_counts(1, previous=a.packed)
    with pytest.raises(TypeError):
        a.class_counts(1, mask=a.packed.astype(float))
    with pytest.raises(ValueError):
        a.class_counts(1, mask=b.packed)
    for invalid in (0, -1, 256):
        with pytest.raises(ValueError):
            a.class_counts(invalid)


def test_class_counts_keep_repeated_seeds(backend):
    tags = np.zeros((17, 9), np.uint8)
    tags[0] = 2
    tags[-1] = 1
    x = np.ones_like(tags, np.float32)
    y = np.zeros_like(x)
    points = [[8, 4], [8, 4], [0, 2], [16, 0]]
    result = sr.Tracer((x, y), tags, backend=backend).connect_points(points)
    assert np.array_equal(result.class_counts(1), [0, 1, 2, 1])
    table = result.class_counts(1, previous=result, mask=[1, 1, 0, 1])
    assert np.array_equal(table, np.diag([0, 0, 2, 1]))


@pytest.mark.parametrize("region", [1, 127, 255])
def test_counts_cover_every_ordered_pair(region):
    # All 16-bit labels, including two hits on ID 255 and partial pairs.
    pairs = np.arange(65536, dtype=np.uint16).reshape(128, 512)
    f = pairs % 256
    b = pairs // 256
    codes = np.where((f > 0) & (b > 0), 1 + (f == region) + (b == region), 0)
    old = np.roll(pairs, region + 1)
    bins = np.roll(codes, region + 1) * 4 + codes
    counts = np.bincount(bins.ravel(), minlength=16).reshape(4, 4)
    previous = sr.Connections(np.asfortranarray(old), 0, "cpu", 1)
    result = sr.Connections(pairs, 0, "cpu", 1)
    assert np.array_equal(result.class_counts(region, previous=previous), counts)
    assert np.array_equal(result.class_counts(region), counts.sum(axis=0))
