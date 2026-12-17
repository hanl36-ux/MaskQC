"""Compare frozen DINOv2 ranking modes on one aligned set of TIFF candidates."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import deep, scale


def compare_modes(masks, image=None, depth=8):
    if image is None:
        return scale.mask_only(masks, depth)
    if any(m.dtype.kind not in "biu" or m.min() < 0 for m in masks):
        raise ValueError("Expected nonnegative integer labels")
    if image.ndim == 2:
        result = scale.planar(image, masks)
        baseline = deep.assess(image, masks)
        result["scores"]["global"] = baseline["scores"]
        result["features"]["global"] = [r["features"] for r in baseline["records"]]
        result["global_review"] = baseline["decision"]
        result["global_risk_grids"] = [grid.tolist() for grid in baseline["maps"]]
    else:
        result = scale.volume(image, [m > 0 for m in masks], depth)
    scores = result["scores"]
    scores["fusion"] = scale.fuse(scores["global"], scores["tiles"]).tolist()
    return result


def main():
    from tifffile import imread

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Omit for mask-only consensus")
    parser.add_argument(
        "--depth", type=int, default=8, help="Slices per slab, 16 for CT"
    )
    parser.add_argument("masks", nargs="+", type=Path)
    args = parser.parse_args()
    image = None
    if args.raw is not None:
        image = imread(args.raw).astype(np.float32)
        image -= image.min()
        if image.max():
            image /= image.max()
    result = compare_modes([imread(p) for p in args.masks], image, args.depth)
    result["candidates"] = [p.name for p in args.masks]
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
