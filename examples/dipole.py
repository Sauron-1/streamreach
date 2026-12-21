"""Compute the open and closed zones of an ideal dipole on a Cartesian grid."""

import argparse
from pathlib import Path

import numpy as np
import streamreach as sr

if __package__:
    from .magnetosphere import plot_slice, summarize
else:
    from magnetosphere import plot_slice, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=129)
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--mode", choices=["fast", "balanced", "refined", "direct"], default="balanced"
    )
    parser.add_argument("--plot", type=Path, help="optional x-z section, requires matplotlib")
    args = parser.parse_args()
    if args.size < 17:
        parser.error("choose a grid of at least 17 points per axis for this example")

    axis = np.linspace(-10.0, 10.0, args.size, dtype=np.float32)
    x, y, z = axis[:, None, None], axis[None, :, None], axis[None, None, :]
    r2 = x * x + y * y + z * z
    inner, outer = 2.0, 9.0
    tags = np.zeros(r2.shape, np.uint8)
    tags[r2 <= inner**2] = 1
    tags[r2 >= outer**2] = 2

    # Regularization only affects the interior of the absorbing sphere.
    factor = np.maximum(r2, 1.0) ** (-2.5)
    field = (3 * x * z * factor, 3 * y * z * factor, (3 * z * z - r2) * factor)
    result = sr.connect(field, tags, axes=(axis,) * 3, backend=args.backend, mode=args.mode)
    print(f"{result.backend}  {args.mode}  {result.integrations:,} directed traces")
    codes = summarize(result, tags)

    # The continuum dipole reaches the equator at L = r^3/(x^2 + y^2).
    # It closes on the inner sphere when L is smaller than the outer radius.
    expected_closed = r2 * np.sqrt(r2) < outer * (x * x + y * y)
    active = tags == 0
    error = np.mean((codes[active] == 3) != expected_closed[active])
    print(f"Closed-zone disagreement with continuous spheres   {error:.3%}")
    if args.plot:
        plot_slice(codes, (axis,) * 3, args.plot)


if __name__ == "__main__":
    main()
