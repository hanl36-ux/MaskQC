"""Export a data-only tree scorer and run it on unseen three-way 2D cases."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .deep import NAMES, Evidence, decision, tokens
from .research import forest, forest_input


def export(folder, omit_agreement=False, summary_only=False):
    with np.load(folder / "forest_training.npz") as data:
        x = {w: data["x" + str(w)] for w in (36, 60)}
        quality = data["dice"]
    indices = [k for k in range(8 if summary_only else 20) if not (omit_agreement and k == 6)]
    x = {w: a[:, :, indices] for w, a in x.items()}
    trained = forest(x, quality, np.ones(len(quality), bool))
    trees = []
    for estimator in trained.estimators_:
        t = estimator.tree_
        counts = t.value[:, 0]
        positive = counts[:, 1] / counts.sum(1)
        trees.append(
            [
                a.tolist()
                for a in (t.children_left, t.children_right, t.feature, t.threshold, positive)
            ]
        )
    with (folder / "leader.csv").open(encoding="utf-8-sig") as f:
        cases = list(csv.DictReader(f))
    rates = {}
    for kind in ("equivalent", "similar", "different"):
        y = [float(r["success"]) for r in cases if r["status"] == kind]
        if len(y) >= 10:
            rates[kind] = (sum(y) + 1) / (len(y) + 2)
    with np.load(folder / "forest_training.npz") as data:
        threshold = np.quantile(np.ptp(data["x60"][:, :, :8], axis=1), 0.9, axis=0)
    if omit_agreement or summary_only:
        rates = {}  # Full-model calibration does not transfer between heads.
    package = dict(indices=indices, trees=trees, spread90=threshold.tolist(), rates=rates)
    np.testing.assert_allclose(
        predict(package, x),
        trained.predict_proba(forest_input(x).reshape(-1, len(indices) * 6))[:, 1].reshape(
            quality.shape
        ),
        atol=1e-12,
    )
    return package


def predict(package, x):
    features = forest_input(x).astype(np.float32)
    out = np.zeros(features.shape[:2])
    for left, right, key, split, value in package["trees"]:
        for (i, j), _ in np.ndenumerate(out):
            k = 0
            while left[k] >= 0:
                k = left[k] if float(features[i, j, key[k]]) <= split[k] else right[k]
            out[i, j] += value[k]
    return out / len(package["trees"])


def evaluate(image, masks, package, *, sem_calibration=False):
    """A separate opt-in scorer. Calibration applies only to comparable SEM data."""
    if len(masks) != 3 or image.ndim != 2:
        raise ValueError("Three 2D semantic candidates required")
    x = {}
    for w in (36, 60):
        ev = Evidence(*tokens(image, w), image.shape)
        rows, risk = zip(*(ev.describe(m) for m in masks))
        x[w] = np.array([[r["features"] + r["layers"] for r in rows]])
    scores = predict(package, {w: v[:, :, package["indices"]] for w, v in x.items()})[0]
    gate = decision(scores, masks, rates=package["rates"] if sem_calibration else None)
    significant = []
    for k, (name, threshold) in enumerate(zip(NAMES, package["spread90"])):
        values = x[60][0, :, k]
        if np.ptp(values) > threshold:
            significant.append(
                dict(
                    feature=name,
                    high=int(np.argmax(values)),
                    low=int(np.argmin(values)),
                    spread=float(np.ptp(values)),
                )
            )
    gate["suggestion"] = {
        "clear": "rank only",
        "equivalent": "check downstream tolerances",
        "similar": "inspect differences",
        "different": "expert review",
    }[gate["status"]]
    return dict(
        scores=scores.tolist(), decision=gate, large_gaps=significant, records=rows
    ), np.stack(risk)


def main():
    from loader import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, help="Study directory to export a model from")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--masks", nargs=3, type=Path)
    parser.add_argument("--out", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--summary-only", action="store_true", help="Use eight scores per grid")
    options.add_argument(
        "--omit-agreement", action="store_true", help="Export the exploratory ablation head"
    )
    parser.add_argument("--sem-calibration", action="store_true")
    args = parser.parse_args()
    if args.folder:
        package = export(args.folder, args.omit_agreement, args.summary_only)
        with args.model.open("x") as fp:
            json.dump(package, fp, allow_nan=False, separators=(",", ":"))
        return
    if not args.raw or not args.masks or not args.out:
        parser.error("Use --raw, --masks and --out for inference")
    image, masks, _ = load(("img_new", args.raw, args.masks))
    result, risk = evaluate(
        image, masks, json.loads(args.model.read_text()), sem_calibration=args.sem_calibration
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "decision.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    np.save(args.out / "risk.npy", risk)


if __name__ == "__main__":
    main()
