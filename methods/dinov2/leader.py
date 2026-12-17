"""Leakage audit and nested batch-held-out, leader-only equivalence diagnostic."""

import argparse
import csv
from pathlib import Path
import numpy as np
import tifffile

from .deep import decision, equivalence
from .research import credit, forest, forest_input, forest_scores
from .sem_study import read, save


def masked_predictions(x, q, groups, outer):
    """Predict each of the other batches with both its and outer labels excluded."""
    pred = np.zeros_like(q)
    for batch in np.unique(groups[groups != outer]):
        test = groups == batch
        train = (groups != outer) & ~test
        pred[test] = forest_scores(forest(x, q, train), {k: v[test] for k, v in x.items()})
    return pred


def audit(folder, manifest):
    from sklearn.ensemble import ExtraTreesClassifier

    data = np.load(folder / "forest_training.npz")
    x = {w: data["x" + str(w)] for w in (36, 60)}
    q = data["dice"]
    with (folder / "ranking.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    names = [r["image"] for r in rows[::3]]
    groups = np.array([r["batch"] for r in rows[::3]])
    generator = np.array([r["model"] for r in rows]).reshape(q.shape)
    scores = np.array([float(r["forest_oof"]) for r in rows]).reshape(q.shape)
    inputs = read(manifest)
    lookup = {}

    def classify(i, s):
        def compare(a, b):
            key = (i, min(a, b), max(a, b))
            if key not in lookup:
                masks = inputs[names[i]]["masks"]
                lookup[key] = equivalence(tifffile.imread(masks[a]), tifffile.imread(masks[b]))
            return lookup[key]

        return decision(s, [0, 1, 2], compare_fn=compare)

    def success(s):
        _, weights = credit(s, q)
        return (weights * ((q >= 0.9) & (q.max(1, keepdims=True) - q <= 0.01))).sum(1)

    labels = success(scores)
    hits = credit(scores, q)[0]
    records, folds = [], []
    features = forest_input(x)
    for batch in np.unique(groups):
        test = groups == batch
        # Independent negative control: can an auditor recover generator identity?
        # Never pass that identity back into quality scoring.
        audit_model = ExtraTreesClassifier(n_estimators=256, min_samples_leaf=4, random_state=725)
        audit_model.fit(features[~test].reshape(-1, features.shape[-1]), generator[~test].ravel())
        identity = audit_model.predict(features[test].reshape(-1, features.shape[-1]))
        inner = masked_predictions(x, q, groups, batch)
        inner_labels = success(inner)
        category = np.array(
            [classify(i, inner[i])["status"] if not test[i] else "held" for i in range(len(names))]
        )
        active = ~test & (category != "clear")
        folds.append(
            dict(
                batch=batch,
                n=int(test.sum()),
                identity_accuracy=float((identity == generator[test].ravel()).mean()),
                top1=float(hits[test].mean()),
            )
        )
        for i in np.flatnonzero(test):
            info = classify(i, scores[i])
            kind = info["status"]
            matched = category == kind
            estimate, base = None, None
            if kind != "clear":
                base = (inner_labels[active].sum() + 1) / (active.sum() + 2)
                if matched.sum() >= 10:
                    estimate = (inner_labels[matched].sum() + 1) / (matched.sum() + 2)
            records.append(
                dict(
                    image=names[i],
                    batch=batch,
                    leader="/".join(generator[i, info["best"]]),
                    margin=float(np.diff(np.sort(scores[i])[-2:])[0]),
                    contenders="/".join(generator[i, info["competitors"]]),
                    status=kind,
                    strict=hits[i],
                    success=labels[i],
                    confidence=estimate,
                    base=base,
                )
            )
        print(folds[-1], flush=True)
    save(folder / "leader.csv", records)
    save(folder / "audit.csv", folds)
    for k in ("clear", "equivalent", "similar", "different"):
        subset = [r for r in records if r["status"] == k]
        if subset:
            print(
                k, len(subset), sum(r["strict"] for r in subset), sum(r["success"] for r in subset)
            )
    valid = [r for r in records if r["confidence"] is not None]
    if valid:
        print(
            "Brier matched",
            len(valid),
            [np.mean([(r[k] - r["success"]) ** 2 for r in valid]) for k in ("base", "confidence")],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    audit(args.folder, args.manifest)
