"""Post-hoc control for consensus. Compare average peer Dice to mask-token agreement."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from .scale_report import COUNTS, measure
from .scale_run import cases
from .sem_study import save


def overlap(masks, semantic):
    """Pairwise average over the union of present foreground classes."""
    if len(masks) < 2 or any(m.shape != masks[0].shape for m in masks):
        raise ValueError("Expected at least two aligned masks")
    totals = np.zeros(len(masks))
    if semantic:
        labels = [set(np.unique(m)) - {0} for m in masks]
    else:
        labels = [{1} for _ in masks]
        masks = [m if m.dtype == bool else m > 0 for m in masks]
    for i, j in combinations(range(len(masks)), 2):
        pairs = []
        for k in labels[i] | labels[j]:
            a, b = masks[i], masks[j]
            if semantic:
                a, b = a == k, b == k
            den = np.count_nonzero(a) + np.count_nonzero(b)
            if den:
                pairs.append(2 * np.count_nonzero(a & b) / den)
        if not pairs:
            raise ValueError("No foreground present in either mask")
        totals[[i, j]] += np.mean(pairs)
    return totals / (len(masks) - 1)


def score(group, root, out):
    from tifffile import imread

    rows = []
    for name, _, paths in cases(group, root):
        if group in ("cryoet", "ct", "sem"):
            masks = [imread(p) if group == "sem" else imread(p) > 0 for p in paths]
        elif group == "uro":
            masks = np.load(paths[0])
        else:
            masks = np.load(out / f"{name}.npz")["masks"]
        values = overlap(masks, group == "sem")
        rows.extend(
            {"case": name, "index": i, "score": v} for i, v in enumerate(values)
        )
        del masks
    save(out / f"{group}-control.csv", rows)


def report(group, out):
    def load(key):
        by_case = {}
        with (out / f"{group}-{key}.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                by_case.setdefault(r["case"], []).append(r)
        return by_case

    control, candidates = load("control"), load("candidates")
    if len(control) != COUNTS[group] or control.keys() != candidates.keys():
        raise ValueError("Incomplete control")
    rows = []
    for name, records in candidates.items():
        if [int(r["index"]) for r in control[name]] != list(range(len(records))):
            raise ValueError("Mismatched candidate indices")
        s = [float(r["score"]) for r in control[name]]
        values = [[float(r[k]) for k in ("dice", "boundary", "error")] for r in records]
        token_scores = np.array([float(r["mask"]) for r in records])
        same = np.array_equal(
            np.max(s) - s <= 1e-12, token_scores.max() - token_scores <= 1e-12
        )
        rows.append(
            dict(group=group, case=name, same_as_mask=int(same), **measure(s, values))
        )
    save(out / f"{group}-overlap.csv", rows)
    print(
        group,
        {
            k: round(float(np.mean([r[k] for r in rows])), 5)
            for k in ("top1", "dice", "pair", "same_as_mask")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=COUNTS)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.group, args.out)
    else:
        score(args.group, args.root, args.out)
