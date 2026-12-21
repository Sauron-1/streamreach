"""Generate independent RK4 endpoints for a 3D field stored as NumPy arrays."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from _reference import evaluate


def components(folder):
    field = []
    for d, letter in enumerate("xyz"):
        nodes = np.load(folder / f"{letter}.npy").astype(np.float64)
        metric = (1 / np.gradient(nodes)).astype(np.float32)
        shape = [1, 1, 1]
        shape[d] = len(nodes)
        a = np.load(folder / f"b{letter}.npy")
        a *= metric.reshape(shape)
        field.append(a)
    return field


def generate(folder, target, sample, h, length):
    target.mkdir(parents=True, exist_ok=True)
    field = components(folder)
    labels = np.load(folder / "faces.npy")
    ids = np.flatnonzero(labels.ravel() == 0)
    if sample:
        ids = np.sort(np.random.default_rng(5171).choice(ids, sample, replace=False))
    steps = int(np.ceil(length / h))
    print("Reference", len(ids), h, steps, flush=True)
    start = time.perf_counter()
    result, costs = evaluate(*field, labels, ids, h, steps)
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            dict(
                points=len(ids),
                h=h,
                seconds=elapsed,
                limit=steps,
                steps=int(costs.sum()),
                percentiles=np.percentile(costs, [0, 25, 50, 90, 99, 100]).tolist(),
                unknown=int(np.sum(((result >> 8) == 0) | ((result & 255) == 0))),
            )
        ),
        flush=True,
    )
    suffix = f"{sample or 'all'}-{h:g}"
    np.save(target / f"ref-ids-{suffix}", ids)
    np.save(target / f"ref-pairs-{suffix}", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--sample", type=int, default=131072, help="0 for all eligible seeds")
    p.add_argument("--h", type=float, default=0.25)
    p.add_argument("--length", type=float, default=4096)
    args = p.parse_args()
    generate(args.folder, args.target, args.sample, args.h, args.length)
