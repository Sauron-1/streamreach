"""Trace a sequence whose streamlines change far from the starting points."""

import argparse
from contextlib import closing

import numpy as np
import streamreach as sr


def geometry():
    tags = np.zeros((193, 97), dtype=np.uint8)
    tags[0] = 1
    tags[-1, :48] = 2
    tags[-1, 48:] = 3
    return tags


def fields(shape, offsets):
    # The upstream velocity is always (1, 0). Farther downstream the
    # transverse velocity is triangular in x. Its integral is the vertical
    # displacement of a streamline that traverses the whole triangle.
    x = np.arange(shape[0], dtype=np.float32)
    profile = np.maximum(1 - np.abs(x - 144) / 16, 0) / 16
    u = np.ones(shape, np.float32)
    v = np.empty_like(u)
    for shift in offsets:
        v[:] = shift * profile[:, None]
        yield u, v  # The same input buffers can be refilled after each yield.


def main(args):
    tags = geometry()
    offsets = [0, 1, 2, 3, 4, 3, 2, 1, 0, -2, -4, 0]
    series = sr.Series(tags, backend=args.backend, threads=args.threads)
    stream = series.map(
        fields(tags.shape, offsets), prefetch=args.prefetch, mode=args.mode, step=args.step
    )
    # Close a partially consumed iterator if the loop exits early.
    with closing(stream):
        previous = None
        for i, result in enumerate(stream):
            # Count only upstream seeds that stay clear of the sides.
            arrivals = result.forward[1:120, 16:81]
            changes = 0 if previous is None else np.count_nonzero(previous != arrivals)
            print(
                f"Frame {i:2d}   offset {offsets[i]:+3d}   "
                f"upper arrivals {np.count_nonzero(arrivals == 3):4d}   "
                f"changed {changes:4d}"
            )
            previous = arrivals.copy()
            del result, arrivals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--mode", choices=["balanced", "fast", "refined", "direct"], default="balanced"
    )
    parser.add_argument("--step", type=float, help="integration step in grid units")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--prefetch", choices=["none", "read", "prepare"], default="read")
    main(parser.parse_args())
