"""Time repeated solves of a prepared frame at several OpenMP thread counts."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from streamreach import Tracer


def compare(args):
    folder = args.input
    field = tuple(np.load(folder / f"b{k}.npy") for k in "xyz")
    axes = tuple(np.load(folder / f"{k}.npy") for k in "xyz")
    labels = np.load(folder / f"{args.case}.npy")
    active = labels == 0
    baseline = np.load(args.compare, mmap_mode="r") if args.compare else None
    if baseline is not None and (baseline.shape != labels.shape or baseline.dtype != np.uint16):
        raise ValueError("expected an equally shaped uint16 endpoint map")
    if min(args.threads) < 1 or args.repeats < 1:
        raise ValueError("thread and repeat counts must be positive")
    for threads in args.threads:
        start = time.perf_counter()
        tracer = Tracer(field, labels, axes=axes, backend="cpu", threads=threads)
        setup = time.perf_counter() - start
        first = None
        elapsed = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            result = tracer.connect(mode=args.mode)
            elapsed.append(time.perf_counter() - start)
            if first is None:
                first = result.packed
            count = result.integrations
            last = result.packed
            del result
        if baseline is None:
            baseline = first
        print(
            json.dumps(
                dict(
                    case=args.case,
                    mode=args.mode,
                    shape=labels.shape,
                    threads=threads,
                    setup=setup,
                    seconds=elapsed,
                    median=statistics.median(elapsed),
                    integrations=count,
                    eligible=int(np.count_nonzero(active)),
                    changed_vs_baseline=int(np.count_nonzero(active & (last != baseline))),
                    changed_first_to_last=int(np.count_nonzero(active & (last != first))),
                )
            ),
            flush=True,
        )
        del tracer, first, last


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--case", choices=["regions", "faces"], default="regions")
    parser.add_argument(
        "--mode", choices=["fast", "balanced", "refined", "direct"], default="balanced"
    )
    parser.add_argument("--threads", type=int, nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--compare", type=Path, help="packed map from an earlier solve")
    compare(parser.parse_args())
