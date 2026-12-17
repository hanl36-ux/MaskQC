"""Evaluate frozen predictions against known candidate quality.

Inputs
  predictions CSV: columns sample_id, candidate_id, score (as written by predict_gui.py)
  answers CSV:     columns sample_id, candidate_id, dice  (true quality per candidate)

Run this only after predictions are final. Answers never flow back into training or
prediction. For the official challenge data use the answers only for the final report.

Metrics per sample (then averaged over samples):
  spearman / kendall  rank correlation between score and true Dice
  top1                1 if the top-scored candidate is a best candidate (ties count)
  regret              best true Dice minus true Dice of the top-scored candidate
  mae                 mean |score - Dice| when scores are used (nan when ranking by logit)
Ties in the prediction count as a random choice among the tied candidates; a constant
prediction gets Spearman 0, not a skipped sample.
Baselines
  random     expected top-1 = (#best candidates)/n, expected Spearman 0, expected regret
  consensus  mean pairwise Dice of each candidate with the others (needs --data, the folder
             with image/ + segmentations/); a reference-free baseline any method should beat

Usage: python -m methods.learned.evaluate PREDICTIONS.csv ANSWERS.csv [--data FOLDER] [--out OUT.csv]
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELDS = ["sample_id", "n", "method", "spearman", "kendall", "top1", "regret", "mae", "best_true", "chosen"]


def _read(path, value):
    """{sample: {candidate: value}}. For predictions a non-empty logit column is preferred
    (same order as score, but no saturation near 1)."""
    table = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        need = {"sample_id", "candidate_id", value}
        if not reader.fieldnames or not need <= set(reader.fieldnames):
            raise ValueError(f"{Path(path).name} needs columns {sorted(need)}")
        use = "logit" if value == "score" and "logit" in reader.fieldnames else value
        for row in reader:
            if row.get("error"):
                continue
            v = row.get(use) if row.get(use) not in (None, "") else row.get(value)
            if v not in (None, ""):
                table[row["sample_id"]][row["candidate_id"]] = float(v)
    return table


def sample_metrics(scores, truth, calibrated=True):
    from scipy.stats import kendalltau, spearmanr
    s, t = np.asarray(scores, float), np.asarray(truth, float)
    best = t.max()
    # Ties in the prediction are broken at random: use the expectation over tied top candidates.
    top = np.isclose(s, s.max(), rtol=0, atol=0)
    out = dict(n=len(t), top1=float((t[top] >= best - 1e-9).mean()), regret=float((best - t[top]).mean()),
               mae=float(np.abs(s - t).mean()) if calibrated else float("nan"),
               best_true=float(best), chosen=float(t[top].mean()))
    if np.ptp(t) == 0 or len(t) < 2:
        out["spearman"] = out["kendall"] = float("nan")  # truth carries no ranking
    elif np.ptp(s) == 0:
        out["spearman"] = out["kendall"] = 0.0  # constant prediction: no ranking information
    else:
        out["spearman"] = float(spearmanr(s, t).statistic)
        out["kendall"] = float(kendalltau(s, t).statistic)
    return out


def random_baseline(truth):
    t = np.asarray(truth, float)
    best = t.max()
    hits = np.isclose(t, best)
    return dict(n=len(t), spearman=0.0, kendall=0.0, top1=float(hits.mean()), regret=float((best - t).mean()),
                mae=float("nan"), best_true=float(best), chosen=float(t.mean()))


def consensus_scores(masks):
    """Mean pairwise Macro Dice of each candidate with all others (reference-free)."""
    if __package__:
        from .perturbation import dice
    else:
        from perturbation import dice
    n = len(masks)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = dice(masks[i], masks[j])[0]
    return m.sum(1) / max(1, n - 1)


def evaluate(predictions, answers, data=None, log=print):
    """Return (rows, summary). rows: per-sample metrics for each method; summary: means."""
    pred, true = _read(predictions, "score"), _read(answers, "dice")
    with Path(predictions).open(encoding="utf-8-sig", newline="") as f:
        calibrated = "logit" not in (csv.DictReader(f).fieldnames or [])
    shared = sorted(set(pred) & set(true))
    if not shared:
        raise ValueError("No sample_id appears in both files")
    for missing in sorted(set(true) - set(pred)):
        log(f"Not predicted: {missing}")
    records = {}
    if data:
        import loader
        records = {r[0]: r for r in loader.samples(data)}
    rows = []
    for sid in shared:
        ids = [c for c in true[sid] if c in pred[sid]]
        if len(ids) < 2:
            log(f"{sid}: fewer than two matched candidates, skipped")
            continue
        if len(ids) < len(true[sid]):
            log(f"{sid}: {len(true[sid]) - len(ids)} candidates without prediction")
        t = [true[sid][c] for c in ids]
        rows.append(dict(sample_id=sid, method="model", **sample_metrics([pred[sid][c] for c in ids], t, calibrated)))
        rows.append(dict(sample_id=sid, method="random", **random_baseline(t)))
        if sid in records:
            import loader
            _, masks, meta = loader.load(records[sid])
            by_id = dict(zip(meta["candidate_ids"], masks))
            if all(c in by_id for c in ids):
                cons = consensus_scores([by_id[c] for c in ids])
                rows.append(dict(sample_id=sid, method="consensus", **sample_metrics(cons, t)))
    summary = {}
    for method in ("model", "consensus", "random"):
        sel = [r for r in rows if r["method"] == method]
        if sel:
            summary[method] = {k: float(np.nanmean([r[k] for r in sel])) if any(
                not math.isnan(r[k]) for r in sel) else float("nan")
                for k in ("spearman", "kendall", "top1", "regret", "mae")}
            summary[method]["samples"] = len(sel)
    return rows, summary


def format_summary(summary):
    lines = [f"{'method':10s} {'samples':>7s} {'Spearman':>9s} {'Kendall':>8s} {'top-1':>6s} {'regret':>7s} {'MAE':>6s}"]
    for method, m in summary.items():
        lines.append(f"{method:10s} {m['samples']:7d} {m['spearman']:9.3f} {m['kendall']:8.3f} {m['top1']:6.2f} "
                     f"{m['regret']:7.3f} {m['mae']:6.3f}")
    return "\n".join(lines)


def write_rows(rows, out):
    with Path(out).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions")
    p.add_argument("answers")
    p.add_argument("--data", help="Folder with image/ + segmentations/ for the consensus baseline")
    p.add_argument("--out", help="Per-sample CSV (default: <predictions>_evaluation.csv)")
    a = p.parse_args()
    rows, summary = evaluate(a.predictions, a.answers, a.data)
    out = a.out or str(Path(a.predictions).with_name(Path(a.predictions).stem + "_evaluation.csv"))
    write_rows(rows, out)
    print(format_summary(summary))
    print("Per-sample results:", out)


if __name__ == "__main__":
    main()
