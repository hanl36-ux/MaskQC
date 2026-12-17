"""Run the traditional method on all SEM images, then (and only then) compare
with key.csv. Usage (from the repo root):

    python methods/traditional/experiments/eval_sem.py --root <sem data> --key <key.csv> --out sem_results.json

Top-1 is reported two ways: strict (proofread is the unique highest score) and
fractional (when k candidates tie for the highest score and proofread is one of
them, the image counts 1/k, the expected accuracy of a random tie-break). The
combined score has no ties on the SEM data, so both give the same number.

Scores are computed first and saved; the key is read only afterwards.
"""
import argparse, csv, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import numpy as np
from loader import samples, load


def score_one(sample):
    from methods.traditional.method import evaluate
    image, masks, meta = load(sample)
    for a in [image, *masks]:
        a.flags.writeable = False
    r = evaluate(image, masks, meta)
    slots = [cid.split("-")[1][0] for cid in meta["candidate_ids"]]  # sem-A_labels -> A
    return sample[0], dict(slots=slots, scores=r["scores"],
                           feature_scores=r["details"]["feature_scores"],
                           raw=r["details"]["raw_features"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    recs = list(samples(a.root))
    if a.limit:
        recs = recs[:a.limit]
    t = time.time()
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, r in ex.map(score_one, recs):
            res[name] = r
    print(f"scored {len(res)} images in {time.time()-t:.0f}s")
    Path(a.out).write_text(json.dumps(res, indent=1))

    # --- predictions frozen above; read the answer key only now ---
    key = {row["image_id"]: row for row in csv.DictReader(open(a.key, encoding="utf-8-sig"))}
    feats = ["combined", "boundary", "contrast", "texture", "agreement", "fragmentation"]
    hits = {f: 0 for f in feats}
    strict = {f: 0 for f in feats}
    tied = {f: 0 for f in feats}
    rank_sum = {f: 0.0 for f in feats}
    n = 0
    for name, r in res.items():
        if name not in key:
            continue
        truth = [key[name][s] for s in r["slots"]]
        if "proofread" not in truth:
            continue
        gi = truth.index("proofread")
        n += 1
        for f in feats:
            if f == "combined":
                s = np.array(r["scores"])
            else:
                s = np.array([r["feature_scores"][cid][f] for cid in r["feature_scores"]])
            best = np.flatnonzero(s == s.max())
            hits[f] += (gi in best) / len(best)          # ties share credit
            strict[f] += int(len(best) == 1 and best[0] == gi)
            tied[f] += int(len(best) > 1)
            rank_sum[f] += 1 + (s > s[gi]).sum() + 0.5 * ((s == s[gi]).sum() - 1)
    print(f"images with a proofread candidate: {n} (random top-1 = 25%)")
    for f in feats:
        print(f"{f:13s} top-1 fractional {100*hits[f]/n:5.1f}%  strict {strict[f]}/{n} = {100*strict[f]/n:5.1f}%"
              f"  images with a tie at the top {tied[f]:3d}  mean rank of proofread {rank_sum[f]/n:.2f} / 4")


if __name__ == "__main__":
    main()
