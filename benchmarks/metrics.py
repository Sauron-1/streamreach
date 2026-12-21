"""Compare complete ordered endpoint maps, including their difficult seeds."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def merge_faces(pairs):
    """Keep 0 and 1, map all of the outer faces to 2."""
    return (np.minimum(pairs >> 8, 2) << 8) | np.minimum(pairs & 255, 2)


def classes(pairs):
    """0 unknown, 1 both outer, 2 one inner (open), 3 both inner (closed)."""
    a, b = pairs >> 8, pairs & 255
    valid = (a != 0) & (b != 0)
    return valid * (np.uint8(a == 1) + np.uint8(b == 1) + 1)


def boundary(volume, valid):
    """Seeds adjacent along a grid axis to another seed with a different label."""
    result = np.zeros(volume.shape, bool)
    for axis in range(volume.ndim):
        v = volume.swapaxes(0, axis)
        ok = valid.swapaxes(0, axis)
        m = result.swapaxes(0, axis)
        both = (v[1:] != v[:-1]) & ok[:-1] & ok[1:]
        m[:-1] |= both
        m[1:] |= both
    return result


def quality(matrix, index):
    tp = int(matrix[index, index])
    return {
        "precision": tp / max(1, int(matrix[:, index].sum())),
        "recall": tp / max(1, int(matrix[index].sum())),
    }


def fraction(n, d):
    return int(n) / max(1, int(d))


class Evaluator:
    """Score all free seeds, or a fixed sample without neighborhood metrics."""

    def __init__(self, folder, reference, tag="regions", h=0.015625, sample=0):
        self.labels = np.load(folder / f"{tag}.npy", mmap_mode="r")
        suffix = f"{sample or 'all'}-{h:g}"
        ids = np.load(reference / f"ref-ids-{suffix}.npy", mmap_mode="r")
        pairs = np.load(reference / f"ref-pairs-{suffix}.npy")
        if ids.shape != pairs.shape or not ids.size:
            raise ValueError("expected one pair per reference seed")
        self.indices = ids if sample else None
        if sample:
            if (
                ids.size != sample
                or ids.min() < 0
                or ids.max() >= self.labels.size
                or np.any(np.diff(ids) <= 0)
                or np.any(self.labels.flat[ids])
            ):
                raise ValueError("expected unique, sorted free seed indices from this frame")
        else:
            self.valid = self.labels == 0
            if not np.array_equal(ids, np.flatnonzero(self.valid)):
                raise ValueError("reference must cover every free seed of this frame")
        self.split = tag == "faces"
        self.reference = pairs if self.split else merge_faces(pairs)
        self.topology = classes(self.reference)
        if sample:
            return
        whole = np.zeros(self.labels.shape, np.uint16)
        whole[self.valid] = self.reference
        self.edge = boundary(whole, self.valid)[self.valid]
        whole[self.valid] = self.topology
        self.separatrix = boundary(whole, self.valid)[self.valid]

    def select(self, output):
        if output.shape == self.labels.shape:
            if self.indices is not None:
                return output.flat[self.indices]
            return output[self.valid]
        if output.shape != self.reference.shape:
            raise ValueError("expected either a complete volume or its free seeds")
        return output

    def score(self, output):
        trial = self.select(output)
        ref = self.reference
        diff = trial ^ ref
        missed = diff != 0
        code = classes(trial)
        types = self.topology
        matrix = np.bincount(4 * types + code, minlength=16).reshape(4, 4)
        directional = np.count_nonzero(diff & 255) + np.count_nonzero(diff >> 8)
        scores = dict(
            points=len(ref),
            disagreements=int(missed.sum()),
            pair_error=float(missed.mean()),
            direction_error=fraction(directional, 2 * len(ref)),
            unknown=int(matrix[:, 0].sum()),
            unknown_reference=int(matrix[0, :].sum()),
            topology_error=float((code != types).mean()),
            confusion=matrix.tolist(),
            closed=quality(matrix, 3),
            open=quality(matrix, 2),
        )
        if self.indices is None:
            edge = self.edge
            near = self.separatrix
            scores.update(
                edge_points=int(edge.sum()),
                edge_pair_error=float(missed[edge].mean()) if edge.any() else None,
                bulk_pair_error=float(missed[~edge].mean()) if not edge.all() else None,
                topology_edge_points=int(near.sum()),
                topology_edge_error=float((code[near] != types[near]).mean())
                if near.any()
                else None,
                topology_bulk_error=float((code[~near] != types[~near]).mean())
                if not near.all()
                else None,
            )
        return scores


def compare(folder, target, tag, h, maps):
    ref = Evaluator(folder, target, tag, h)
    for path in maps:
        trial = np.load(path, mmap_mode="r")
        if not ref.split and str(path.name).startswith("ref-pairs-"):
            trial = merge_faces(trial)
        print(json.dumps(dict(name=path.name, tag=tag, **ref.score(trial))), flush=True)
    legacy = [path for path in maps if path.name.startswith("legacy-")]
    for first, second in itertools.combinations(legacy, 2):
        a = ref.select(np.load(first, mmap_mode="r"))
        b = ref.select(np.load(second, mmap_mode="r"))
        print(
            json.dumps(dict(pair=[first.name, second.name], variation=float((a != b).mean()))),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("maps", nargs="+", type=Path)
    parser.add_argument("--tag", choices=("regions", "faces"), default="regions")
    parser.add_argument("--h", type=float, default=0.015625)
    options = parser.parse_args()
    compare(options.folder, options.reference, options.tag, options.h, options.maps)
