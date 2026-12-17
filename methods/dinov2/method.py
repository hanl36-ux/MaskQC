"""Reference-free candidate ranking from frozen DINOv2 patch features."""
from functools import lru_cache
import math

import numpy as np

from . import encoder, weights
from .features import FEATURE_NAMES, mean, summarize
from .spatial import REGION_WEIGHT, SIGMA, View, local_boxes

MAP_BUDGET = 128 * 1024**2


def _unavailable(reason, **details):
    return dict(method="dinov2", available=False, scores=None, heatmaps=None,
                details=dict(reason=reason, **details))


def _regions(mask, kind):
    if kind == "binary":
        if mask.any():
            yield None, mask != 0
    else:
        for label in np.unique(mask):
            if label:
                yield int(label), mask == label


def _score_region(region, label, view, zoom_view, target):
    entry = dict(label=label, pixels=int(region.sum()), score=None)
    if entry["pixels"] == region.size:
        entry["unresolved"] = "no exterior"
        return entry
    if entry["pixels"] < 4:
        entry["unresolved"] = "fewer than four foreground pixels"
        return entry
    coverage = view.project(region)
    stats, risk = view.measure(coverage)
    entry["global"] = stats
    entry["peak"] = view.peak(risk)
    view.paint(target, risk)
    whole = stats["score"]
    # Native or upsampled fields with adequate support need no additional crop.
    if whole is not None and max(region.shape) <= max(view.geometry["resized_yx"]):
        entry["score"] = whole
        return entry

    crops = []
    for box in local_boxes(region, small=whole is None):
        zoom = zoom_view(box)
        if zoom is None:
            continue
        local, local_risk = zoom.measure(zoom.project(region))
        crops.append(dict(**zoom.geometry, **local))
        zoom.paint(target, local_risk)
        peak = zoom.peak(local_risk)
        if peak and (not entry["peak"] or peak["risk"] > entry["peak"]["risk"]):
            entry["peak"] = peak
    entry["crops"] = crops
    local_score = mean(c["score"] for c in crops)
    entry["local_score"] = local_score
    if whole is not None:
        # Give global and local evidence equal weight regardless of crop count.
        entry["score"] = mean([whole, local_score])
        return entry
    if local_score is not None:
        entry["score"] = local_score
        if stats["edge"] is not None and stats["explained_variance"] is not None:
            global_signal = math.sqrt(stats["edge"] * stats["explained_variance"])
            entry["score"] = math.sqrt(local_score * global_signal)
        return entry
    entry["unresolved"] = "insufficient interior, exterior or boundary patch support"
    return entry


def _slice(model, image, planes, targets, kind, z, previous):
    """Share both the full grid and repeated zooms; release them at the end of the slice."""
    constant = image.max() == image.min()
    if constant or not any(m.any() for m in planes):
        if previous is not None:
            previous[:] = [None] * len(previous)
        rows = [dict(z=z, score=None, regions=[],
                     unresolved="empty mask" if not m.any() else "constant image") for m in planes]
        return rows, None, 0
    view = View(model, image, (0, 0, *image.shape))
    zoom_count = 0

    @lru_cache(maxsize=16)
    def zoom_view(box):
        nonlocal zoom_count
        y, x, bottom, right = box
        tile = image[y:bottom, x:right]
        if tile.shape == image.shape or tile.max() == tile.min():
            return None
        zoom_count += 1
        return View(model, image, box, zoom=True)

    rows = []
    for i, (mask, target) in enumerate(zip(planes, targets)):
        regions = [_score_region(region, label, view, zoom_view, target)
                   for label, region in _regions(mask, kind)]
        supported = [r["score"] for r in regions if r["score"] is not None]
        row = dict(z=z, regions=regions, score=None)
        if previous is not None:
            # Foreground union avoids matching unrelated instance IDs across z.
            current = view.foreground(view.project(mask != 0)) if supported else None
            if current is not None and previous[i] is not None:
                row["adjacent_foreground_cosine"] = float(np.clip(current @ previous[i], -1, 1))
            previous[i] = current
        if supported:
            row["score"] = math.fsum(supported) / len(supported)
        if not regions:
            row["unresolved"] = "empty mask"
        elif len(supported) != len(regions):
            row["unresolved"] = "one or more unresolved regions"
        rows.append(row)
    return rows, view.geometry, zoom_count


def _summarize(rows):
    features = summarize(rows)
    score = features["image_score"]
    missing = [r["z"] for r in rows if "unresolved" in r]
    # Empty sections are common at the ends of a volume. Review them separately.
    review = sorted((r for r in rows if r.get("unresolved") != "empty mask"),
                    key=lambda r: ("unresolved" not in r, r["score"] or 0.0, r["z"]))
    return dict(score=score, image_score=score, abstained=score is None,
                features=features, feature_vector=[features[k] for k in FEATURE_NAMES],
                resolved_slices=sum(r["score"] is not None for r in rows), unresolved_slices=missing,
                review_first=[r["z"] for r in review[:max(1, math.ceil(len(rows) * 0.1))]],
                slices=rows)


def evaluate(image, masks, metadata):
    """Score in the original candidate order. No filenames, references or fitting."""
    try:
        model = encoder.load_model()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return _unavailable(f"{type(exc).__name__}: {exc}")
    kind = metadata["mask_type"]
    if kind not in ("binary", "semantic", "instance"):
        raise ValueError(f"Unknown mask type: {kind}")
    volume = image.ndim == 3
    stack = image if volume else image[None]
    mask_stacks = masks if volume else [m[None] for m in masks]
    make_maps = image.size * 4 * len(masks) <= MAP_BUDGET
    maps = [np.zeros(stack.shape, np.float32) if make_maps else None for _ in masks]
    history = [[] for _ in masks]
    encoded, zoom_count, geometry = [], 0, None
    previous = [None] * len(masks) if volume else None
    for z, section in enumerate(stack):
        rows, grid, nzoom = _slice(model, section, [m[z] for m in mask_stacks],
                                  [h[z] if h is not None else None for h in maps], kind, z, previous)
        if grid is not None:
            geometry = grid
            encoded.append(z)
            zoom_count += nzoom
        for records, row in zip(history, rows):
            records.append(row)

    candidates = [_summarize(rows) for rows in history]
    details = dict(model=weights.MODEL, revision=weights.REVISION, device="cpu",
                   patch_size=encoder.PATCH, embedding_dim=encoder.DIM,
                   mode="slice-wise 2D" if volume else "2D", mask_type=kind,
                   preview=bool(metadata.get("preview", False)),
                   evaluated_slices=list(range(len(stack))), encoded_slices=encoded,
                   zoom_encodings=zoom_count, full_view=geometry,
                   aggregation="mean supported IDs within slice, then mean supported slices",
                   formula="sqrt(explained_variance * ((1-w)*edge + w*region_separation))",
                   region_weight=REGION_WEIGHT,
                   region_separation="(2*(1-cos_io) + (1-cos_bi) + (1-cos_bo)) / 8",
                   detrend_sigma_patches=SIGMA,
                   zoom_rule="mean global and local scores; see README for tiny regions",
                   feature_names=list(FEATURE_NAMES),
                   ranking_signal="DINOv2 image_score",
                   heatmaps="patch boundary review signal" if make_maps else "omitted: 128 MiB budget",
                   candidates=candidates)
    if not any(c["resolved_slices"] for c in candidates):
        return _unavailable("No candidate has sufficient image and mask support.", **details)
    # The shared interface requires finite numbers. Preserve nulls in details.
    scores = [c["image_score"] if not c["abstained"] else 0.0 for c in candidates]
    heatmaps = [None if c["abstained"] or m is None else (m if volume else m[0])
                for c, m in zip(candidates, maps)]
    return dict(method="dinov2", available=True, scores=scores, heatmaps=heatmaps, details=details)
