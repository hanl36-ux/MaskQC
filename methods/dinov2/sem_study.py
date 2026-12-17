"""Evaluate frozen three-mask outputs. All ground truth handling stays offline."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile
from .deep import NAMES, conflicts, decision
from .research import credit, metrics, study, validate_forest


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read(path):
    return json.loads(path.read_text())


def summarize(scores, q, comp):
    indices = np.random.default_rng(421).integers(len(q), size=(5000, len(q)))
    rows = []
    for name, s in scores.items():
        hits, weights = credit(s, q)
        lo, hi = np.quantile(hits[indices].mean(1), [0.025, 0.975])
        row = dict(
            method=name,
            **metrics(s, q, comp),
            low=lo,
            high=hi,
            below90=float((weights * (q < 0.9)).sum()),
        )
        rows.append(row)
        print(
            name,
            *(round(row[k], 5) for k in ("top1", "pair", "dice", "multi_top1", "low", "high")),
            row["below90"],
            flush=True,
        )
    return rows


def analyze(folder, manifest, mapping):
    files = sorted((folder / "candidates").glob("*.json"))
    checks = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  candidates/{p.name}\n" for p in files
    )
    if len(files) != 338 or checks != (folder / "frozen.sha256").read_text():
        raise ValueError("Incomplete or changed feature files")
    inputs, ref = read(manifest), read(mapping)
    names = sorted(inputs)
    groups = np.array(
        [next(t for t in Path(inputs[n]["raw"]).parts if t.startswith("batch_")) for n in names]
    )
    if len(names) != 169 or len(np.unique(groups)) != 7:
        raise ValueError("Incomplete SEM cohort")
    labels = np.array([ref[n]["models"] for n in names])
    quality = np.array([read(folder / "reference" / f"{n}.json") for n in names])
    q = quality[:, :, 0]
    comp = (q + quality[:, :, 1] + 1 - quality[:, :, 2]) / 3
    print("Best Dice and composite agree:", int((q.argmax(1) == comp.argmax(1)).sum()))
    x, records = {}, {}
    singles, rows, peaks = [], [], []
    for w in (36, 60):

        def load_set(key):
            return [read(folder / key / f"{n}-{w}.json") for n in names]

        records[w] = load_set("candidates")
        truth = load_set("reference")
        x[w] = np.array([[r["features"] + r["layers"] for r in case] for case in records[w]])
        gt = np.array([r[0]["features"] + r[0]["layers"] for r in truth])
        keys = list(NAMES) + [f"L{i + 1}" for i in range(12)]
        for j, k in enumerate(keys):
            a = x[w][:, :, j]
            delta = np.abs(a - gt[:, j, None])
            best = np.argmax(q, axis=1)
            worst = np.argmin(q, axis=1)
            ix = np.arange(len(q))
            singles.append(
                dict(
                    width=w,
                    feature=k,
                    **metrics(a, q, comp),
                    reference=gt[:, j].mean(),
                    best=a[ix, best].mean(),
                    worst=a[ix, worst].mean(),
                    gap_best=delta[ix, best].mean(),
                    gap_worst=delta[ix, worst].mean(),
                    closer=(delta[ix, best] < delta[ix, worst]).mean(),
                )
            )
        for i, n in enumerate(names):
            for j, r in enumerate(records[w][i] + truth[i]):
                candidate = j < 3
                a = x[w][i, j] if candidate else gt[i]
                rows.append(
                    dict(
                        image=n,
                        width=w,
                        role=labels[i, j] if candidate else "reference",
                        dice=q[i, j] if candidate else 1,
                        boundary=quality[i, j, 1] if candidate else 1,
                        area_error=quality[i, j, 2] if candidate else 0,
                        **dict(zip(keys, a)),
                    )
                )
                if candidate and w == 60:
                    peaks.append(
                        dict(image=n, model=labels[i, j], box=str(r["peak_yxyx"]), risk=r["risk"])
                    )
    save(folder / "features.csv", rows)
    save(folder / "single.csv", singles)
    save(folder / "peaks.csv", peaks)
    scores, rules, table, folds = study(x, q, comp, groups)
    # Select a separate composite objective using the same search space.
    other, multi_rules, _, _ = study(x, comp, q, groups)
    scores["composite_oof"] = other["search_oof"]
    scores["multi_head_oof"] = other["head_oof"]
    scores["forest_oof"] = validate_forest(x, q, groups)
    scores["multi_forest_oof"] = validate_forest(x, comp, groups)
    rules["multi_head"] = multi_rules["head"]
    rules["multi_search"] = multi_rules["search"]
    np.savez(folder / "forest_training.npz", x36=x[36], x60=x[60], dice=q, composite=comp)
    for k in ("model_1", "model_2", "model_3"):
        scores[k] = (labels == k).astype(float)
    save(folder / "combinations.csv", table)
    save(folder / "folds.csv", folds)
    save(folder / "summary.csv", summarize(scores, q, comp))
    print("Search winner", rules["search"])
    print("Best pairwise", max(table, key=lambda r: r["pair"]))
    print("Best mean Dice", max(table, key=lambda r: r["dice"]))
    print("Best composite", max(table, key=lambda r: r["multi_top1"]))
    (folder / "rules.json").write_text(json.dumps(rules, allow_nan=False))
    np.savez(folder / "predictions.npz", **scores)
    flags, predictions = [], []
    for i, n in enumerate(names):
        for flag in conflicts(x[60][i, :, :8]):
            flags.append(
                dict(
                    image=n,
                    dimension=flag["dimension"],
                    high=labels[i, flag["higher"]],
                    low=labels[i, flag["lower"]],
                    gap=flag["gap"],
                    correct=int(q[i, flag["higher"]] > q[i, flag["lower"]]),
                )
            )
        for j in range(3):
            predictions.append(
                dict(
                    image=n,
                    batch=groups[i],
                    model=labels[i, j],
                    dice=q[i, j],
                    composite=comp[i, j],
                    **{k: s[i, j] for k, s in scores.items() if not k.startswith("model_")},
                )
            )
    save(folder / "flags.csv", flags)
    save(folder / "ranking.csv", predictions)
    confidence(folder, inputs, names, groups, labels, scores["fixed"], q)


def confidence(folder, inputs, names, groups, labels, s, q):
    """Test calibration only on fixed scores, avoiding leakage through recipe choice."""
    records = []
    weights = credit(s, q)[1]
    acceptable = (weights * ((q >= 0.90) & (q.max(1, keepdims=True) - q <= 0.01))).sum(1)
    for i, n in enumerate(names):
        masks = [tifffile.imread(p) for p in inputs[n]["masks"]]
        info = decision(s[i], masks)
        records.append(
            dict(
                image=n,
                batch=groups[i],
                leader="/".join(labels[i, info["best"]]),
                margin=float(np.diff(np.sort(s[i])[-2:])[0]),
                contenders="/".join(labels[i, info["competitors"]]),
                status=info["status"],
                success=acceptable[i],
                confidence=None,
                base=None,
            )
        )
    status = np.array([r["status"] for r in records])
    active = status != "clear"
    for i in np.flatnonzero(active):
        train = (groups != groups[i]) & active
        same = train & (status == status[i])
        if train.any():
            records[i]["base"] = float((acceptable[train].sum() + 1) / (train.sum() + 2))
        if same.sum() >= 10:
            records[i]["confidence"] = float((acceptable[same].sum() + 1) / (same.sum() + 2))
    save(folder / "confidence.csv", records)
    for k in np.unique(status):
        print(k, int((status == k).sum()), float(acceptable[status == k].mean()))
    valid = [r for r in records if r["confidence"] is not None]
    if valid:
        print(
            "Brier",
            len(valid),
            [
                np.mean([(r[key] - r["success"]) ** 2 for r in valid])
                for key in ("base", "confidence")
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "manifest", "mapping"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    analyze(**vars(args))
