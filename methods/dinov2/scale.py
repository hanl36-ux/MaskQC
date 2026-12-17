"""Offline scale ablations. Scoring never receives a reference or candidate ID."""

import itertools

import numpy as np

from . import encoder
from .deep import Evidence, standardized, tokens


def partitions(shape, layout):
    """Exact cover, including the last partial rows and columns."""
    y, x = [np.linspace(0, n, k + 1, dtype=int) for n, k in zip(shape, layout)]
    for a, b in itertools.pairwise(y):
        for c, d in itertools.pairwise(x):
            yield np.s_[a:b, c:d]


def planes(data, depth):
    """Consecutive Z means with exact slice counts. Binary masks become occupancy."""
    if depth < 1 or data.ndim != 3 or not len(data):
        raise ValueError("Expected a nonempty ZYX volume and positive depth")
    for start in range(0, len(data), depth):
        chunk = data[start : start + depth]
        yield chunk.mean(axis=0, dtype=np.float32), len(chunk)


def mask_view(labels):
    """Render foreground and internal label interfaces without encoding class numbers."""
    from scipy.ndimage import maximum_filter, minimum_filter

    edge = maximum_filter(labels, 5) != minimum_filter(labels, 5)
    return (labels > 0).astype(np.float32) * 0.6 + edge.astype(np.float32) * 0.4


def mask_features(views, width):
    """Average leave-self-out cosine similarity at registered patches, by depth."""
    import torch
    from torch.nn.functional import normalize

    if len(views) < 2 or len({v.shape for v in views}) != 1:
        raise ValueError("Need aligned candidate views")
    if all(np.array_equal(views[0], v) for v in views[1:]):
        return np.ones((len(views), 3))
    size = tuple(
        14 * max(2, round(width * n / max(views[0].shape))) for n in views[0].shape
    )
    model = encoder.load_model()
    states = [encoder.encode_layers(model, v, size, (1, 6)) for v in views]
    features = []
    for layer in (1, 6, 12):
        vectors = normalize(
            torch.from_numpy(np.stack([s[layer] for s in states])), dim=-1
        )
        flat = vectors.flatten(1).numpy()
        sim = (flat @ flat.T).astype(float) / np.prod(vectors.shape[1:3])
        np.fill_diagonal(sim, 0)
        features.append(sim.sum(1) / (len(views) - 1))
    return np.stack(features, axis=1)


def image_features(image, masks, layout, width, semantic=False):
    """Return numerator and weight per mask. Homogeneous tiles carry no contrast."""
    total = np.zeros((len(masks), 8))
    weight = np.zeros((len(masks), 1))
    for tile in partitions(image.shape, layout):
        view = image[tile]
        if np.ptp(view) == 0:
            continue
        evidence = Evidence(*tokens(view, width), view.shape)
        for i, mask in enumerate(masks):
            m = mask[tile]
            regions = [m == k for k in np.unique(m) if k] if semantic else [m]
            rows = []
            for region in regions:
                p = evidence.coverage(region)
                if min(p.sum(), (1 - p).sum()) > 1e-5:
                    rows.append(evidence.region(p)[0])
            if rows:
                total[i] += view.size * np.mean(rows, axis=0)
                weight[i] += view.size
    return total, weight


def finish(total, weight):
    if (weight <= 0).any() or not np.isfinite(total).all():
        raise ValueError("No usable contrast for at least one candidate")
    return total / weight


def zscore(vector):
    s = np.asarray(vector)
    return (s - s.mean()) / max(1e-7, s.std())


def fuse(first, second):
    """Equal-weight fusion of two score vectors for the same candidates."""
    return (zscore(first) + zscore(second)) / 2


def summarize(features):
    scores = {k: standardized(v).mean(-1).tolist() for k, v in features.items()}
    return {"features": {k: v.tolist() for k, v in features.items()}, "scores": scores}


def volume_masks(masks, depth=8, width=20):
    """Mask-only ablation, callable without any raw intensity data."""
    if len(masks) < 2 or any(
        m.shape != masks[0].shape or m.dtype != bool for m in masks
    ):
        raise ValueError("Expected aligned binary masks")
    total = np.zeros((len(masks), 3))
    for slab in zip(*(planes(m, depth) for m in masks), strict=True):
        total += slab[0][1] * mask_features([m for m, _ in slab], width)
    return total / len(masks[0])


def volume(image, masks, depth=8, width=20):
    if (
        image.ndim != 3
        or len(masks) < 2
        or not np.isfinite(image).all()
        or any(m.shape != image.shape or m.dtype != bool for m in masks)
    ):
        raise ValueError("Expected finite ZYX and matching binary masks")
    features = {}
    support = {}
    for key, layout in (("global", (1, 1)), ("tiles", (2, 2))):
        total = np.zeros((len(masks), 8))
        weights = np.zeros((len(masks), 1))
        for (view, count), *slab in zip(
            planes(image, depth), *(planes(m, depth) for m in masks), strict=True
        ):
            rows, w = image_features(view, [m for m, _ in slab], layout, width)
            total += rows * count
            weights += w * count
        features[key] = finish(total, weights)
        support[key] = (weights[:, 0] / image.size).tolist()
    features["mask"] = volume_masks(masks, depth, width)
    return dict(
        shape=list(image.shape),
        depth=depth,
        width=width,
        support=support,
        **summarize(features),
    )


def planar(image, masks):
    if (
        image.ndim != 2
        or not np.isfinite(image).all()
        or len(masks) < 2
        or any(
            m.shape != image.shape or m.dtype.kind not in "biu" or m.min() < 0
            for m in masks
        )
    ):
        raise ValueError("Expected aligned YX masks")
    layout = (2, 3) if image.shape[1] > image.shape[0] else (2, 2)
    tiles = finish(
        *image_features(image, masks, layout, 28 if layout == (2, 3) else 40, True)
    )
    mask = mask_features([mask_view(m) for m in masks], 36)
    return summarize({"tiles": tiles, "mask": mask})


def mask_only(masks, depth=8):
    """Standalone peer agreement. Return all tied leaders in zero-based input order."""
    if len(masks) < 2 or any(
        m.shape != masks[0].shape or m.dtype.kind not in "biu" or m.min() < 0
        for m in masks
    ):
        raise ValueError("Expected aligned nonnegative label masks")
    if masks[0].ndim == 2:
        features = mask_features([mask_view(m) for m in masks], 36)
    elif masks[0].ndim == 3:
        features = volume_masks([m > 0 for m in masks], depth)
    else:
        raise ValueError("Expected YX or ZYX")
    result = summarize({"mask": features})
    scores = np.asarray(result["scores"]["mask"])
    result["leaders"] = np.flatnonzero(scores.max() - scores <= 1e-12).tolist()
    return result


if __name__ == "__main__":
    import argparse
    import json

    from tifffile import imread

    parser = argparse.ArgumentParser(
        description="Mask-only DINOv2 consensus on aligned TIFFs"
    )
    parser.add_argument("masks", nargs="+")
    parser.add_argument(
        "--depth", type=int, default=8, help="3D slices per slab, use 16 for CT"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            mask_only([imread(p) for p in args.masks], args.depth), allow_nan=False
        )
    )
