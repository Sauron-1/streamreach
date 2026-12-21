"""Classify a rectilinear magnetic field stored as NumPy arrays. See docs/validation.md."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import streamreach as sr


def classify(result, regions):
    """Codes for unresolved, exterior, open, closed and terminal samples."""
    codes = result.hits(1)
    codes += np.uint8(1)
    mask = result.resolved
    np.logical_not(mask, out=mask)
    codes[mask] = 0
    np.not_equal(regions, 0, out=mask)
    codes[mask] = 4
    return codes


def summarize(result, regions):
    codes = classify(result, regions)
    # bincount converts its input to platform integers. Chunk it so a
    # multi-gigabyte map does not need an eight-times-larger copy.
    flat = codes.ravel(order="K")
    counts = np.zeros(5, np.int64)
    chunk = 1 << 22
    for start in range(0, flat.size, chunk):
        counts += np.bincount(flat[start : start + chunk], minlength=5)
    for name, count in zip(("unknown", "exterior", "open", "closed", "terminal"), counts):
        print(f"{name:>10} {count:12,d}")
    return codes


def sample_free(regions, count, seed=5171):
    """A uniform sample without storing all the free indices at once."""
    n = regions.size - np.count_nonzero(regions)
    ranks = np.random.default_rng(seed).choice(n, min(n, count), replace=False)
    ranks.sort()
    ids = np.empty_like(ranks)
    chunk = 1 << 20
    seen = start = 0
    for offset in range(0, regions.size, chunk):
        if start == len(ids):
            break
        valid = regions.flat[offset : offset + chunk] == 0
        end = seen + np.count_nonzero(valid)
        stop = np.searchsorted(ranks, end)
        if stop > start:
            ids[start:stop] = offset + np.flatnonzero(valid)[ranks[start:stop] - seen]
        seen, start = end, stop
    return np.column_stack(np.unravel_index(ids, regions.shape))


def check_sample(tracer, result, regions, count):
    """Check both suspected interfaces and points away from them."""
    seeds = sample_free(regions, count)
    if not len(seeds):
        print("No free points to check")
        return
    print(f"Checking {len(seeds):,} random free seeds using {result.storage} storage")
    original = result.packed[tuple(seeds.T)]
    distance = result.step * result.max_steps
    h = min(0.125, result.step / 2)
    method = "refined" if result.refined else "direct"
    previous = None
    for step in (h, h / 2):
        start = time.perf_counter()
        checked = tracer.connect_points(
            seeds, mode=method, step=step, max_steps=math.ceil(distance / step)
        )
        elapsed = time.perf_counter() - start
        mismatch = np.mean(checked.packed != original)
        print(
            f"Independent {method} step {step:g}  {elapsed:.4f} s  {mismatch:.3%} changed from map"
        )
        if previous is not None:
            print(
                f"Step halving changed {np.mean(checked.packed != previous):.3%} of checked pairs"
            )
        previous = checked.packed


def plot_slice(codes, axes, path):
    """Render the x-z plane nearest y=0 using the actual mesh coordinates."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    x, y, z = axes
    j = np.argmin(np.abs(y))
    colors = ["#c8435b", "#244868", "#49b9ad", "#ffc255", "#dbe2e8"]
    names = ["Unresolved", "Exterior", "Open", "Closed", "Terminal"]
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    ax.pcolormesh(
        x,
        z,
        codes[:, j, :].T,
        shading="nearest",
        cmap=ListedColormap(colors),
        vmin=-0.5,
        vmax=4.5,
        rasterized=True,
    )
    ax.set_aspect("equal")
    ax.set(xlabel="x", ylabel="z")
    ax.set_title(f"Field-line connectivity at y = {y[j]:g}", loc="left", pad=12)
    legend = [Patch(facecolor=c, label=n) for n, c in zip(names, colors)]
    ax.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory of prepared NumPy arrays")
    parser.add_argument("--backend", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument(
        "--mode", choices=["fast", "balanced", "refined", "direct"], default="balanced"
    )
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--storage", choices=["float32", "float16"], default="float32")
    parser.add_argument("--step", type=float, help="step length in grid units")
    parser.add_argument("--max-steps", type=int, help="step limit per integrated direction")
    parser.add_argument("--stride", type=int, help="starting lattice spacing, a power of two")
    parser.add_argument("--reuse", type=int, help="steps between probes, zero to disable")
    parser.add_argument("--faces", action="store_true", help="keep six distinct exterior face IDs")
    parser.add_argument("--save", type=Path, help="save both endpoints as one uint16 .npy array")
    parser.add_argument("--boundary", type=Path, help="save a Boolean mask of connectivity changes")
    parser.add_argument("--plot", type=Path, help="optional x-z section, requires matplotlib")
    parser.add_argument(
        "--check",
        type=int,
        default=0,
        help="check this many random free seeds directly at two smaller steps",
    )
    args = parser.parse_args()
    if args.check < 0:
        parser.error("--check requires a nonnegative count")

    axes = [np.load(args.folder / f"{d}.npy") for d in "xyz"]
    field = [np.load(args.folder / f"b{d}.npy") for d in "xyz"]
    regions = np.load(args.folder / ("faces.npy" if args.faces else "regions.npy"))
    start = time.perf_counter()
    tracer = sr.Tracer(
        field, regions, axes=axes, backend=args.backend, threads=args.threads, storage=args.storage
    )
    del field
    result = tracer.connect(
        mode=args.mode,
        step=args.step,
        max_steps=args.max_steps,
        stride=args.stride,
        reuse=args.reuse,
    )
    elapsed = time.perf_counter() - start
    print(
        f"{result.backend}  {args.mode}  {result.storage}  {elapsed:.4f} s  {result.integrations:,} directed traces"
        f"  step {result.step:g}  stride {result.stride}  reuse {result.reuse}"
    )
    if args.check:
        check_sample(tracer, result, regions, args.check)
    del tracer
    codes = summarize(result, regions)
    if args.save:
        np.save(args.save, result.packed)
    if args.boundary:
        np.save(args.boundary, result.boundary(1, mask=regions == 0))
    if args.plot:
        plot_slice(codes, axes, args.plot)


if __name__ == "__main__":
    main()
