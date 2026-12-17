"""Choose feature weights on the DEV split only (batches 01-03), then report the
held-out TEST split (batches 04-07). Reads the feature scores saved by eval_sem.py.

    python methods/traditional/experiments/select_weights.py sem_results.json <key.csv> <data.csv>

Grid: every weighting in steps of 0.1 that sums to 1. The weights in method.py are
the mean of all weightings within 2 points of the best dev top-1 (fractional ties),
rounded to 3 decimals; this script prints them as "chosen weights".
"""
import csv, itertools, json, sys
import numpy as np

res = json.load(open(sys.argv[1]))
key = {r["image_id"]: r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8-sig"))}
data = {r["image_id"]: r for r in csv.DictReader(open(sys.argv[3], encoding="utf-8-sig"))}
batch = {k: v["image"].split("/")[2] for k, v in data.items()}
F = ["boundary", "contrast", "texture", "agreement", "fragmentation"]
DEV = {"batch_01", "batch_02", "batch_03"}
METHOD_WEIGHTS = {"boundary": 0.069, "contrast": 0.092, "texture": 0.646, "agreement": 0.054,
                  "fragmentation": 0.138}  # copy of WEIGHTS in method.py


def table(names):
    X, G = [], []
    for k in names:
        r = res[k]
        X.append([[r["feature_scores"][c][f] for f in F] for c in r["feature_scores"]])
        G.append([key[k][s] for s in r["slots"]].index("proofread"))
    return np.array(X), np.array(G)


def top1(X, G, w):
    s = X @ w
    best = s == s.max(1, keepdims=True)
    return float((best[np.arange(len(G)), G] / best.sum(1)).mean())


def strict(X, G, w):
    """Images where proofread is the unique highest score (count, ties)."""
    s = X @ w
    best = s == s.max(1, keepdims=True)
    ok = best[np.arange(len(G)), G] & (best.sum(1) == 1)
    return int(ok.sum()), int((best.sum(1) > 1).sum())


dev = [k for k in res if batch[k] in DEV]
test = [k for k in res if batch[k] not in DEV]
Xd, Gd = table(dev); Xt, Gt = table(test)
grid = [w for w in itertools.product(range(11), repeat=len(F)) if sum(w) == 10]
scored = sorted(((top1(Xd, Gd, np.array(w) / 10), w) for w in grid), reverse=True)
best_acc = scored[0][0]
# among near-best weightings (within 2 points), average them for stability
near = np.array([w for a, w in scored if a >= best_acc - 0.02]) / 10
w = near.mean(0)
print("dev images", len(dev), "test images", len(test))
print("best dev top-1 %.1f%%, %d weightings within 2 points" % (100 * best_acc, len(near)))
print("chosen weights", dict(zip(F, np.round(w, 3))))
print("dev top-1 %.1f%%   TEST top-1 %.1f%%  (fractional)" % (100 * top1(Xd, Gd, w), 100 * top1(Xt, Gt, w)))
print("method.py weights:", METHOD_WEIGHTS)
wm = np.array([METHOD_WEIGHTS[f] for f in F])
rows = [("combined (method.py)", wm)] + [(f, np.array([f == g for g in F], float)) for f in F]
print(f"{'':22s} {'dev frac':>9s} {'dev strict':>12s} {'test frac':>10s} {'test strict':>13s} {'test ties':>9s}")
for name, e in rows:
    sd, _ = strict(Xd, Gd, e); st, tt = strict(Xt, Gt, e)
    print(f"{name:22s} {100*top1(Xd,Gd,e):8.1f}% {sd:5d}/{len(Gd)} {100*top1(Xt,Gt,e):9.1f}% {st:6d}/{len(Gt)} {tt:9d}")
