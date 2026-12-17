"""Offline 2D ablation on the SEM regression set. No reference inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import encoder
from .spatial import View


def neighbors(features):
    """Indices of the three closest other tokens by cosine in a 7x7 window."""
    h, w, _ = features.shape
    if h * w < 4:
        raise ValueError("Insufficient local context")
    grid = np.arange(h * w).reshape(h, w)
    padded = np.pad(grid, 3, constant_values=-1)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (7, 7))
    indices = windows.reshape(h * w, 49)
    flat = features.reshape(h * w, -1)
    sim = np.empty(indices.shape, np.float32)
    for k, index in enumerate(indices.T):
        sim[:, k] = np.einsum("ij,ij->i", flat, flat[index])
    sim[(indices == -1) | (indices == grid.ravel()[:, None])] = -np.inf
    closest = np.argsort(-sim, axis=1, kind="stable")[:, :3]
    return np.take_along_axis(indices, closest, axis=1)


def consistency(p, near):
    """Can similar nearby patches predict this patch's foreground fraction?"""
    mass = np.zeros_like(p)
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        jump = np.abs(p[a] - p[b])
        mass[a] += jump
        mass[b] += jump
    if mass.sum() <= 1e-5:
        raise ValueError("No supported boundary")
    estimate = p.ravel()[near].mean(axis=1).reshape(p.shape)
    return float(1 - np.average(np.abs(estimate - p), weights=mass))


def evidence(view, p):
    stats, _ = view.measure(p)
    if stats["score"] is not None:
        return stats["score"], False
    if None in (stats["edge"], stats["explained_variance"]):
        raise ValueError("Insufficient image evidence")
    # Thin regions without pure interior/exterior patches.
    return (stats["edge"] * stats["explained_variance"]) ** 0.5, True


def score(image, masks):
    """One image-only grid for every candidate and every semantic class."""
    if image.ndim != 2 or any(m.shape != image.shape for m in masks):
        raise ValueError("Aligned 2D inputs required")
    size = tuple(encoder.PATCH * max(1, round(n * 60 / max(image.shape))) for n in image.shape)
    layers = encoder.encode_layers(encoder.load_model(), image, size, (1, 3, 6, 9))
    base = View.from_grid(layers[1], layers[12], image.shape)
    pooled = np.mean([a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)
                      for a in layers.values()], axis=0)
    pooled /= np.maximum(np.linalg.norm(pooled, axis=-1, keepdims=True), 1e-8)
    multi = View.from_grid(pooled, pooled, image.shape)
    near = neighbors(layers[12])
    predictions = []
    for mask in masks:
        rows = []
        for label in np.unique(mask):
            if label == 0:
                continue
            p = base.project(mask == label)
            a, fa = evidence(base, p)
            b, fb = evidence(multi, p)
            rows.append((a, b, consistency(p, near), fa, fb))
        if not rows:
            raise ValueError("Empty candidate")
        a, b, c = np.mean(np.array(rows)[:, :3], axis=0)
        predictions.append(dict(shared=float(a), multilayer=float(b), local=float(c),
                                classes=len(rows), fallbacks=[sum(row[k] for row in rows) for k in (3, 4)]))
    return dict(geometry=base.geometry, predictions=predictions)


def main():
    from loader import load, samples
    from .export import select, verify_source

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sample", action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for record in select(samples(args.root), "sem", args.sample):
        verify_source(record, "sem")
        image, masks, meta = load(record)
        if meta["preview"]:
            raise ValueError("Full images required")
        result = score(image, masks)
        result["candidate_ids"] = meta["candidate_ids"]
        payload = json.dumps(result, allow_nan=False)
        with (args.out / (record[0] + ".json")).open("x") as f:
            f.write(payload)
        print(record[0], flush=True)


if __name__ == "__main__":
    main()
