"""Memory-light scoring and Dice for large TIFF volumes (e.g. 512^3 with 10 candidates).

The model only looks at up to max_slices slices, so volumes are scanned page by page to find
slices with foreground and only those slices are read. Dice and the consensus baseline are
accumulated over blocks of slices. Peak memory stays in the hundreds of MB instead of ~5 GB.
"""
from pathlib import Path

import numpy as np
import tifffile

BLOCK = 32  # slices per block for streamed statistics


def _pages(path):
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        return series.shape, len(series.pages) if series.ndim == 3 else 1


def _read(path, key=None):
    return tifffile.imread(path, key=key)


def _blocks(depth):
    for start in range(0, depth, BLOCK):
        yield range(start, min(depth, start + BLOCK))


def foreground_slices(mask_paths, depth):
    """Boolean per Z slice: any candidate has foreground there."""
    union = np.zeros(depth, bool)
    for path in mask_paths:
        for block in _blocks(depth):
            a = _read(path, key=block)
            union[list(block)] |= a.reshape(len(block), -1).any(1)
    return union


def predict_files(raw, mask_paths, weights):
    """Same result as method.predict on the full arrays, reading only the slices it uses."""
    if __package__:
        from . import dataset as ds
        from . import domain
        from .method import load, predict, weight_groups
    else:
        import dataset as ds
        import domain
        from method import load, predict, weight_groups
    shape, _ = _pages(raw)
    for path in mask_paths:
        if _pages(path)[0] != shape:
            raise ValueError(f"Shape mismatch: {Path(path).name}")
    if len(shape) == 2:
        return predict(_read(raw).astype(np.float32), [_read(p).astype(np.int32) for p in mask_paths], weights)
    # Slice count of the first model group trained on volumes (or without a profile).
    max_slices = None
    for _, group in weight_groups(weights):
        if group:
            _, meta, _ = load(group[0])
            profile = domain.read_profile(group[0], meta)
            if max_slices is None or not profile or 3 in profile.get("ndim", []):
                max_slices = meta["config"].get("max_slices", 16)
            if not profile or 3 in profile.get("ndim", []):
                break
    z = ds.pick_slices(foreground_slices(mask_paths, shape[0]), max_slices or 16)
    image = _read(raw, key=z).astype(np.float32).reshape(len(z), *shape[1:])
    masks = [_read(p, key=z).astype(np.int32).reshape(len(z), *shape[1:]) for p in mask_paths]
    # Every loaded slice has foreground in some candidate, so predict() keeps them all.
    scores, details = predict(image, masks, weights)
    details["slices"] = z
    return scores, details


def _counts(a, b):
    """Per-label sizes in a, in b, and their agreement, as dicts."""
    out = []
    for values in (a, b, a[a == b]):
        ids, n = np.unique(values, return_counts=True)
        out.append({int(i): int(c) for i, c in zip(ids, n) if i})
    return out


def _macro(totals):
    sa, sb, hit = totals
    labels = set(sa) | set(sb)
    if not labels:
        return 1.0
    return float(np.mean([2 * hit.get(k, 0) / (sa.get(k, 0) + sb.get(k, 0)) for k in labels]))


def _add(totals, part):
    for t, p in zip(totals, part):
        for k, v in p.items():
            t[k] = t.get(k, 0) + v


def dice_files(reference, candidate):
    """Macro Dice (perturbation.dice definition) between two label TIFFs, streamed by blocks."""
    shape, _ = _pages(reference)
    if _pages(candidate)[0] != shape:
        raise ValueError(f"Shape mismatch: {Path(candidate).name}")
    totals = ({}, {}, {})
    blocks = [None] if len(shape) == 2 else list(_blocks(shape[0]))
    for block in blocks:
        _add(totals, _counts(_read(reference, key=block), _read(candidate, key=block)))
    return _macro(totals)


def consensus_files(mask_paths):
    """Mean pairwise Macro Dice of each candidate with the others, streamed by blocks."""
    shape, _ = _pages(mask_paths[0])
    n = len(mask_paths)
    totals = {(i, j): ({}, {}, {}) for i in range(n) for j in range(i + 1, n)}
    blocks = [None] if len(shape) == 2 else list(_blocks(shape[0]))
    for block in blocks:
        arrays = [_read(p, key=block) for p in mask_paths]
        for (i, j), t in totals.items():
            _add(t, _counts(arrays[i], arrays[j]))
    m = np.zeros((n, n))
    for (i, j), t in totals.items():
        m[i, j] = m[j, i] = _macro(t)
    return m.sum(1) / max(1, n - 1)
