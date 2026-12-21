"""Compare the positions of magnetic connectivity interfaces in index space."""

import argparse
import json
from pathlib import Path

import numpy as np
from metrics import boundary, classes


def grow(surface, valid):
    """Expand by one face-sharing neighbor, staying in the free domain."""
    result = surface.copy()
    for i in range(surface.ndim):
        src = surface.swapaxes(0, i)
        dst = result.swapaxes(0, i)
        dst[1:] |= src[:-1]
        dst[:-1] |= src[1:]
    return result & valid


def scores(reference, trial, valid):
    """Match interface samples in either direction within 0, 1 and 2 edges."""
    r, p = reference, trial
    # NumPy may return integer scalars that the JSON encoder cannot serialize.
    n_ref = int(np.count_nonzero(reference))
    n_trial = int(np.count_nonzero(trial))
    recall, precision = [], []
    for level in range(3):
        if level:
            r, p = grow(r, valid), grow(p, valid)
        recall.append(int(np.count_nonzero(p & reference)) / n_ref if n_ref else None)
        precision.append(int(np.count_nonzero(r & trial)) / n_trial if n_trial else None)
    return dict(reference=n_ref, predicted=n_trial, recall=recall, precision=precision)


def compare(folder, results, paths, step):
    valid = np.load(folder / "regions.npy") == 0
    ids = np.load(results / f"ref-ids-all-{step:g}.npy", mmap_mode="r")
    if not np.array_equal(ids, np.flatnonzero(valid)):
        raise ValueError("reference and terminal mask differ")

    def read(path):
        pairs = np.load(path, mmap_mode="r")
        if pairs.shape == valid.shape:
            pairs = pairs[valid]
        if pairs.shape != ids.shape:
            raise ValueError(f"unexpected volume shape in {path}")
        code = np.zeros_like(valid, dtype=np.uint8)
        code[valid] = classes(pairs)
        # An unknown endpoint cannot establish a physical interface.
        known = valid & (code != 0)
        closed = boundary(code == 3, known)
        outer = boundary(code == 1, known)
        return closed, outer

    reference = read(results / f"ref-pairs-all-{step:g}.npy")
    for path in paths:
        predicted = read(path)
        result = dict(
            name=path.relative_to(results).as_posix()
            if path.is_relative_to(results)
            else path.name,
            closed=scores(reference[0], predicted[0], valid),
            exterior=scores(reference[1], predicted[1], valid),
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("maps", nargs="+", type=Path)
    parser.add_argument("--h", type=float, default=1 / 64)
    options = parser.parse_args()
    compare(options.input, options.reference, options.maps, options.h)
