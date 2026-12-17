"""Reproduce a synthetic ranking study. No official files or references are loaded."""
import argparse
import json

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
from scipy.stats import spearmanr

from pipeline import run_pipeline


def example(seed, stress):
    rng = np.random.default_rng(seed)
    y, x = np.indices((167, 209))
    ry, rx = rng.integers(18, 39, size=2)
    cy, cx = rng.integers(60, 107), rng.integers(65, 140)
    shape = ("ellipse", "ring", "rectangle")[seed % 3]
    truth = ((y - cy) / ry)**2 + ((x - cx) / rx)**2 < 1
    if shape == "ring":
        truth &= ((y - cy) / (ry - 8))**2 + ((x - cx) / (rx - 8))**2 > 1
    if shape == "rectangle":
        truth = (np.abs(y - cy) < ry) & (np.abs(x - cx) < rx)
    signal = gaussian_filter(truth.astype(float), 1.5)
    if stress:
        # Weaker target contrast plus a correlated background unrelated to the mask.
        clutter = gaussian_filter(rng.normal(size=x.shape), 6)
        signal = 0.25 * signal + 0.15 * clutter / clutter.std()
    raw = signal + rng.normal(0, 0.18, x.shape) + 0.45 * (x / x.max())
    if seed % 2:
        raw = -raw
    image = ((raw - raw.min()) / np.ptp(raw)).astype(np.float32)
    masks = [truth, binary_erosion(truth, iterations=4), binary_dilation(truth, iterations=4),
             np.roll(truth, 8, axis=1), np.roll(truth, 18, axis=1)]
    order = rng.permutation(len(masks))
    return image, [masks[i].astype(np.int32) for i in order], truth, shape


def measure(seed, stress):
    image, masks, truth, shape = example(seed, stress)
    ids = list(range(len(masks)))
    meta = dict(candidate_ids=ids, ndim=2, mask_type="binary", background=0,
                preview=False, spacing=None, full_shape=image.shape, sample_id="synthetic")
    result = run_pipeline(image, masks, meta, methods=["dinov2"])["dinov2"]
    if not result["available"]:
        raise RuntimeError(result.get("error") or result["details"]["reason"])
    # Compute reference metrics only AFTER inference. GT never enters metadata.
    dice = [float(2 * (m & truth).sum() / (m.sum() + truth.sum())) for m in masks]
    scores = result["scores"]
    rho = float(spearmanr(scores, dice).statistic) if len(set(scores)) > 1 else None
    return dict(seed=seed, shape=shape, scores=scores, dice=dice,
                top1=dice[result["ranking"][0]] == max(dice), spearman=rho,
                abstentions=sum(c.get("abstained", False) for c in result["details"]["candidates"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    seeds = {"dev": range(30), "dev_stress": range(2000, 2030),
             "test": range(3000, 3060), "stress": range(4000, 4060)}
    parser.add_argument("--split", choices=seeds, default="test")
    args = parser.parse_args()
    rows = [measure(seed, args.split.endswith("stress")) for seed in seeds[args.split]]
    rho = [row["spearman"] for row in rows if row["spearman"] is not None]
    print(json.dumps(dict(split=args.split, images=len(rows), hits=sum(r["top1"] for r in rows),
                          mean_spearman=float(np.mean(rho)) if rho else None, defined=len(rho),
                          abstentions=sum(r["abstentions"] for r in rows), rows=rows),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
