"""Leave one deep measure out and locate exceptionally large deep feature differences."""

from pathlib import Path
import argparse
import csv
import numpy as np
from .research import validate_forest, metrics
from .sem_study import save
from .deep import NAMES


def main(folder):
    data = np.load(folder / "forest_training.npz")
    q = data["dice"]
    x = {w: data[f"x{w}"] for w in (36, 60)}
    with (folder / "ranking.csv").open(encoding="utf-8-sig") as f:
        cases = list(csv.DictReader(f))
    groups = np.array([r["batch"] for r in cases[::3]])
    pred = np.load(folder / "predictions.npz")["forest_oof"]
    rows = []
    # Thresholds are from the other six batches, without quality labels.
    for k, key in enumerate(NAMES):
        feature = x[60][:, :, k]
        spread = np.ptp(feature, axis=1)
        for i, group in enumerate(groups):
            threshold = np.quantile(spread[groups != group], 0.9)
            if spread[i] <= threshold:
                continue
            high = feature[i].argmax()
            low = feature[i].argmin()
            a, b = (high, low) if pred[i, high] > pred[i, low] else (low, high)
            rows.append(
                dict(
                    image=cases[3 * i]["image"],
                    dimension=key,
                    spread=spread[i],
                    p90=threshold,
                    high=cases[3 * i + high]["model"],
                    low=cases[3 * i + low]["model"],
                    pick=cases[3 * i + a]["model"],
                    actual=cases[3 * i + q[i].argmax()]["model"],
                    pair_hit=int(q[i, a] > q[i, b]),
                )
            )
    save(folder / "large_gaps.csv", rows)
    ablation = []
    raw = np.arange(20)
    trials = [(key, np.setdiff1d(raw, [k, 8] if k == 0 else [k])) for k, key in enumerate(NAMES)]
    trials.extend([("all_layer_edges", np.arange(8)), ("only_layer_edges", np.arange(8, 20))])
    for key, cols in trials:
        s = validate_forest({w: v[:, :, cols] for w, v in x.items()}, q, groups)
        row = dict(trial=key, **metrics(s, q, data["composite"]))
        print(key, row["top1"], flush=True)
        ablation.append(row)
    for w in x:
        s = validate_forest({w: x[w]}, q, groups)
        ablation.append(dict(trial="only_width_" + str(w), **metrics(s, q, data["composite"])))
    save(folder / "ablation.csv", ablation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    main(parser.parse_args().folder)
