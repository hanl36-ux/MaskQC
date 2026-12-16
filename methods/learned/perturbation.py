"""Generate reproducible mask errors from one label map at a time."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile

OPS = ("dilate", "erode", "shift", "boundary", "drop")
if __package__:
    from .mask_io import FORMATS, read_array
else:
    from mask_io import FORMATS, read_array


def check(mask):
    if mask.ndim not in (2, 3) or not mask.size or mask.dtype.kind not in "bui":
        raise ValueError("Expected a nonempty integer YX or ZYX label map")
    if mask.min() < 0 or mask.max() > 2147483647:
        raise ValueError("Label IDs must be in [0, 2147483647]")


def perturb(mask, operation, radius=1, seed=0):
    """Return a new array. Radius is in grid steps, or component count for drop."""
    from scipy import ndimage as ndi

    check(mask)
    if radius < 1 or not isinstance(radius, (int, np.integer)):
        raise ValueError("radius must be a positive integer")
    rng = np.random.default_rng(seed)
    if operation == "shift":
        offsets = np.zeros(mask.ndim, dtype=int)
        offsets[rng.integers(mask.ndim)] = rng.choice([-radius, radius])
        return ndi.shift(mask, offsets, order=0, mode="constant", cval=0)
    if operation == "drop":
        out = mask.copy()
        for _ in range(radius):
            ids = np.unique(out)
            ids = ids[ids != 0]
            if not len(ids):
                break
            parts, count = ndi.label(out == rng.choice(ids))
            out[parts == rng.integers(1, count + 1)] = 0
        return out
    if operation not in ("erode", "dilate", "boundary"):
        raise ValueError(f"Unknown operation: {operation}")
    out = mask.copy()
    for _ in range(radius):
        if operation == "erode":
            low = ndi.minimum_filter(out, size=3, mode="constant", cval=0)
            high = ndi.maximum_filter(out, size=3, mode="constant", cval=0)
            out[low != high] = 0
        elif operation == "dilate":
            # Random priority for simultaneous claims, independent of numeric IDs.
            prev = out.copy()
            for axis in rng.permutation(mask.ndim):
                for step in rng.permutation([-1, 1]):
                    neighbor = np.roll(prev, step, axis=axis)
                    edge = [slice(None)] * mask.ndim
                    edge[axis] = 0 if step == 1 else -1
                    neighbor[tuple(edge)] = 0
                    np.copyto(out, neighbor, where=out == 0)
        else:
            # Copy neighboring labels within randomly selected spatial blocks.
            block = 5
            grid = tuple((n + block - 1) // block for n in mask.shape)
            directions = rng.integers(0, 2 * mask.ndim + 1, grid, dtype=np.uint8)
            for axis in range(mask.ndim):
                directions = directions.repeat(block, axis=axis)
            directions = directions[tuple(slice(n) for n in mask.shape)]
            prev = out.copy()
            for axis in range(mask.ndim):
                for j, step in enumerate((-1, 1)):
                    neighbor = np.roll(prev, step, axis=axis)
                    edge = [slice(None)] * mask.ndim
                    edge[axis] = 0 if step == 1 else -1
                    neighbor[tuple(edge)] = prev[tuple(edge)]
                    np.copyto(out, neighbor, where=directions == 2 * axis + j)
    return out


def dice(reference, candidate):
    """Macro Dice over nonzero IDs present in either mask. Both empty = 1."""
    check(reference)
    check(candidate)
    if reference.shape != candidate.shape:
        raise ValueError("Shape mismatch")
    counts = {}
    for start in range(0, reference.size, 1048576):
        a = reference.flat[start:start + 1048576]
        b = candidate.flat[start:start + 1048576]
        for index, values in enumerate((a, b, a[a == b])):
            ids, sizes = np.unique(values, return_counts=True)
            for label, size in zip(ids.tolist(), sizes.tolist()):
                if label:
                    counts.setdefault(int(label), [0, 0, 0])[index] += size
    scores = {k: 2 * hit / (a + b) for k, (a, b, hit) in counts.items()}
    return (sum(scores.values()) / len(scores) if scores else 1.0), scores


def read_mask(path, choose=None):
    arr = read_array(path, choose)
    check(arr)
    return arr


def generate(source, output, radii=(1, 3), operations=OPS, seed=42, mask=None):
    source, output = Path(source), Path(output)
    paths = sorted(source.iterdir()) if source.is_dir() else [source]
    paths = [p for p in paths if p.is_file() and p.name.lower().endswith(FORMATS)]
    if not paths:
        raise ValueError("No supported mask files found")
    if mask is not None and len(paths) != 1:
        raise ValueError("Select one input for a preloaded mask")
    preloaded = mask
    if len(paths) == 1 and mask is None:
        preloaded = read_mask(paths[0])
    output.mkdir(parents=True, exist_ok=False)
    with (output / "scores.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["source", "candidate", "operation", "radius", "seed",
                         "macro_dice", "dice_by_id", "changed_pixels", "empty"])
        for path in paths:
            mask = preloaded if preloaded is not None else read_mask(path)
            for op in dict.fromkeys(operations):
                for radius in dict.fromkeys(radii):
                    result = perturb(mask, op, radius, seed)
                    score, details = dice(mask, result)
                    name = f"{path.name}__{op}_{radius}.tif"
                    tifffile.imwrite(output / name, result, photometric="minisblack",
                                     metadata={"axes": "ZYX" if mask.ndim == 3 else "YX"})
                    writer.writerow([path.name, name, op, radius, seed, score,
                                     json.dumps(details), np.count_nonzero(mask != result),
                                     not result.any()])
                    del result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Mask file or flat directory")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--radii", nargs="+", type=int, default=[1, 3])
    parser.add_argument("--ops", nargs="+", choices=OPS, default=OPS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.source, args.output, args.radii, args.ops, args.seed)
    print(args.output / "scores.csv")
