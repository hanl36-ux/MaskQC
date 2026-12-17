"""Offline ranking diagnostics. Never used to score images or fit a ranker."""
import numpy as np


def fuse(scores):
    """Equal-weight mean rank, higher is better. Average ranks for ties."""
    from scipy.stats import rankdata

    scores = np.asarray(scores, float)
    if scores.ndim != 3 or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores [method, image, candidate]")
    return rankdata(scores, axis=-1).mean(axis=0)


def decisions(scores, dice, *, pairs=False):
    """Return margins, selected loss and uniform tie weights per decision.

    Shape is [image, decision, option]. For top-1 there is one decision per
    image. For pairs the options are unique unordered pairs in index order.
    """
    scores, dice = np.asarray(scores, float), np.asarray(dice, float)
    if scores.ndim != 2 or scores.shape != dice.shape or scores.shape[1] < 2:
        raise ValueError("Expected matching [image, candidate] arrays")
    if not np.isfinite(scores).all() or not np.all((0 <= dice) & (dice <= 1)):
        raise ValueError("Invalid score or Dice")
    if pairs:
        indices = np.stack(np.triu_indices(scores.shape[1], k=1), axis=1)
        scores, dice = scores[:, indices], dice[:, indices]
    else:
        scores, dice = scores[:, None, :], dice[:, None, :]
    margin = np.diff(np.sort(scores, axis=2)[:, :, -2:], axis=2).squeeze(-1)
    best = scores == scores.max(axis=2, keepdims=True)
    return margin, dice.max(axis=2, keepdims=True) - dice, best / best.sum(axis=2, keepdims=True)


def hits(loss, weights, tolerance):
    """Credit any choice within tolerance of the best reference Dice."""
    if not 0 <= tolerance <= 1:
        raise ValueError("Invalid tolerance")
    valid = loss <= (tolerance + 1e-12 if tolerance else 0)
    return (valid * weights).sum(axis=2), valid.mean(axis=2)


def bins(reference, margin):
    # Keep equal rank gaps (e.g. thirds) together despite floating-point subtraction.
    cuts = np.quantile(np.round(reference, 14), [1 / 3, 2 / 3])
    return cuts, np.searchsorted(cuts, np.round(margin, 14), side="right")


def held_out(margin, success, groups):
    """Diagnostic only. Recompute bins and rates outside each held-out batch."""
    groups = np.asarray(groups)
    if margin.shape != success.shape or groups.shape != (len(margin),) or len(set(groups)) < 2:
        raise ValueError("At least two image groups required")
    estimates = np.empty_like(margin, float)
    baseline = np.empty_like(margin, float)
    for group in np.unique(groups):
        test = groups == group
        _, index = bins(margin[~test], margin)
        y = success[~test]
        count = np.bincount(index[~test].ravel(), minlength=3)
        total = np.bincount(index[~test].ravel(), weights=y.ravel(), minlength=3)
        prior = (y.sum() + 1) / (y.size + 2)
        rates = np.where(count, (total + 1) / (count + 2), prior)
        estimates[test] = rates[index[test]]
        baseline[test] = prior
    return estimates, baseline


def interval(success, selected):
    """95% percentile interval resampling images, keeping their pairs together."""
    n = len(success)
    rng = np.random.default_rng(617)
    samples = rng.integers(n, size=(5000, n))
    num = (success * selected).sum(axis=1)[samples].sum(axis=1)
    den = selected.sum(axis=1)[samples].sum(axis=1)
    keep = den > 0
    if not keep.any():
        raise ValueError("Empty bin")
    return np.quantile(num[keep] / den[keep], [0.025, 0.975])


def summarize(scores, dice, groups, *, pairs):
    """Describe frozen predictions. The bands are exploratory, not deployment cutoffs."""
    margin, loss, weights = decisions(scores, dice, pairs=pairs)
    cuts, index = bins(margin, margin)
    rows = []
    for tolerance in (0, .005, .01, .02, .03, .05):
        success, chance = hits(loss, weights, tolerance)
        row = dict(tolerance=tolerance, hit=float(success.mean()), chance=float(chance.mean()))
        if tolerance in (0, .01):
            estimated, pooled = held_out(margin, success, groups)

            def brier(p):
                # Expected binary loss when the top rank has multiple winners.
                return float(np.mean(p**2 + success * (1 - 2 * p)))

            row.update(brier=brier(estimated), constant_brier=brier(pooled), bands=[])
            for band in range(3):
                selected = index == band
                if selected.any():
                    row["bands"].append(dict(
                        band=band, count=int(selected.sum()), hit=float(success[selected].mean()),
                        interval=interval(success, selected).tolist()))
        rows.append(row)
    return dict(cuts=cuts.tolist(), decisions=margin.size, rows=rows)


def main():
    """Read only frozen predictions and a separate post-inference evaluation CSV."""
    import argparse
    import csv
    import json
    from pathlib import Path

    from .export import REGRESSION

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    args = parser.parse_args()
    names = sorted(REGRESSION["sem"])
    records = [json.loads((args.predictions / (name + ".json")).read_text()) for name in names]
    scores = {key: np.array([[p[key] for p in r["predictions"]] for r in records])
              for key in ("shared", "multilayer", "local")}
    scores["fusion"] = fuse(list(scores.values()))
    reference = {}
    with args.evaluation.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = r["sample"], r["candidate"]
            if key in reference:
                raise ValueError(f"Duplicate evaluation row {key}")
            reference[key] = r
    groups, dice = [], []
    for name, record in zip(names, records):
        ids = record["candidate_ids"]
        if len(ids) != 4 or len(set(ids)) != 4:
            raise ValueError(f"Expected four distinct candidates for {name}")
        rows = [reference[name, identifier] for identifier in ids]
        group, = {r["batch"] for r in rows}
        groups.append(group)
        dice.append([float(r["reference_dice"]) for r in rows])
    results = {key: {mode: summarize(s, dice, groups, pairs=mode == "pairs")
                     for mode in ("top1", "pairs")} for key, s in scores.items()}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
