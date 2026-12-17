"""Rotate images within each batch, keeping the same masks, quality labels and splits."""

import argparse
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import tifffile
from .deep import Evidence, joint
from .research import validate_forest, credit, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    folder = args.folder
    inputs = json.loads(args.manifest.read_text())
    out = folder / "mismatch"
    out.mkdir(exist_ok=True)
    names = sorted(inputs)
    groups = np.array(
        [next(t for t in Path(inputs[n]["raw"]).parts if t.startswith("batch_")) for n in names]
    )
    other = np.empty(len(groups), int)
    for g in np.unique(groups):
        ids = np.where(groups == g)[0]
        other[ids] = np.roll(ids, len(ids) // 2)
    if (other == np.arange(len(groups))).any() or (groups != groups[other]).any():
        raise ValueError("Invalid permutation")
    if args.shard is not None:
        for i in range(args.shard, len(names), 3):
            n = names[i]
            m = names[other[i]]
            masks = [tifffile.imread(p) for p in inputs[n]["masks"]]
            src = hashlib.sha256(Path(inputs[m]["raw"]).read_bytes()).hexdigest()
            for w in (36, 60):
                with np.load(folder / f"{m}-{w}.npz") as data:
                    if data["source"] != src:
                        raise ValueError("Changed image")
                    evidence = Evidence(data["features"], data["attention"], masks[0].shape)
                rows = [evidence.describe(mask)[0] for mask in masks]
                np.save(out / f"{n}-{w}.npy", [r["features"] + r["layers"] for r in rows])
            print(n, m, flush=True)
        return
    data = np.load(folder / "forest_training.npz")
    q = data["dice"]
    x = {w: np.stack([np.load(out / f"{n}-{w}.npy") for n in names]) for w in (36, 60)}
    results = {"fixed": joint(x[60][:, :, :8]), "forest_oof": validate_forest(x, q, groups)}
    original = np.load(folder / "predictions.npz")
    indices = np.random.default_rng(421).integers(len(q), size=(5000, len(q)))
    with (folder / "control.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "matched", "mismatched", "gain", "low", "high", "pair", "dice"])
        for key, s in results.items():
            diff = credit(original[key], q)[0] - credit(s, q)[0]
            lo, hi = np.quantile(diff[indices].mean(1), [0.025, 0.975])
            row = metrics(s, q, data["composite"])
            line = [
                key,
                credit(original[key], q)[0].mean(),
                row["top1"],
                diff.mean(),
                lo,
                hi,
                row["pair"],
                row["dice"],
            ]
            print(line)
            writer.writerow(line)


if __name__ == "__main__":
    main()
