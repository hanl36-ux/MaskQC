"""Score 3D volumes with the traditional method, then (only afterwards) compare
with the sample ground truth. Usage from the repo root:

    python methods/traditional/experiments/eval_volumes.py --root <cryoET or sCT data> --out results.json --only-gt

All volumes are scored in full (no preview slab). Ground truth is read only
after every score has been written to disk.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import numpy as np
import tifffile
from loader import samples, load


def dice(a, b):
    a = a > 0; b = b > 0
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * np.logical_and(a, b).sum() / s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only-gt", action="store_true", help="score only volumes that have ground truth")
    a = p.parse_args()
    from methods.traditional.method import evaluate

    gt_dir = next(Path(a.root).rglob("sample_groundtruth"), None)
    gt_names = {f.name.split("_gt")[0] for f in gt_dir.glob("*_gt.tif*")} if gt_dir else set()
    recs = [s for s in samples(a.root) if not a.only_gt or s[0] in gt_names]
    res = {}
    t0 = time.time()
    for s in recs:
        t = time.time()
        image, masks, meta = load(s)
        r = evaluate(image, masks, meta)
        res[s[0]] = dict(ids=meta["candidate_ids"], scores=r["scores"], shape=list(image.shape),
                         slices=r["details"]["slices"], seconds=round(time.time() - t, 1),
                         feature_scores=r["details"]["feature_scores"])
        print(f"{s[0]} {image.shape} {len(masks)} candidates {time.time()-t:.1f}s", flush=True)
        del image, masks
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"scored {len(res)} volumes in {time.time()-t0:.0f}s")

    # --- scores frozen above; read ground truth only now ---
    if not gt_dir:
        return
    rows = []
    for name in sorted(gt_names & set(res)):
        gt = tifffile.imread(next(gt_dir.glob(name + "_gt.tif*")))
        rec = next(x for x in samples(a.root) if x[0] == name)
        d = np.array([dice(tifffile.imread(pth), gt) for pth in rec[2]])
        s = np.array(res[name]["scores"])
        fs = res[name]["feature_scores"]
        agree = np.array([fs[i]["agreement"] for i in res[name]["ids"]])
        pick = int(np.argmax(s)); pick_ag = int(np.argmax(agree))
        rk = lambda v: np.argsort(np.argsort(v))
        rho = float(np.corrcoef(rk(s), rk(d))[0, 1]) if len(d) > 2 else float("nan")
        rows.append((name, len(d), d.max(), d.mean(), d[pick], d[pick_ag], rho))
    print("\nvolume     n  bestDice  meanDice(random)  traditional  agreement-only  Spearman(score,Dice)")
    for r in rows:
        print(f"{r[0]:9s} {r[1]:2d}  {r[2]:.3f}     {r[3]:.3f}             {r[4]:.3f}        {r[5]:.3f}          {r[6]:+.2f}")
    g = np.array([[r[2] - r[4], r[2] - r[3], r[2] - r[5]] for r in rows])
    print(f"\nmean Dice gap to best: traditional {g[:,0].mean():.3f}, random {g[:,1].mean():.3f}, agreement-only {g[:,2].mean():.3f}")
    print(f"picked the best candidate in {sum(abs(r[2]-r[4])<1e-9 for r in rows)}/{len(rows)} volumes")


if __name__ == "__main__":
    main()
