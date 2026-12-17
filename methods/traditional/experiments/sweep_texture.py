"""Dev-only sweep of the texture feature's parameters (batches 01-03).

    python methods/traditional/experiments/sweep_texture.py <sem data> <key.csv>
"""
import csv, itertools, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path.cwd()))
import numpy as np
from scipy import ndimage as ndi
from loader import samples, load

DEV = ("batch_01", "batch_02", "batch_03")
WINS = (3, 5, 9, 15)
BANDS = (2, 3, 5)
ZONES = (2, 4, 8)
ST = ndi.generate_binary_structure(2, 1)


def tex_map(img, w):
    m = ndi.uniform_filter(img, w); s = ndi.uniform_filter(img * img, w)
    return np.sqrt(np.clip(s - m * m, 0, None))


def effect(a, b, stat):
    if a.size < 5 or b.size < 5:
        return np.nan
    if stat == "mean":
        return abs(a.mean() - b.mean()) / (np.sqrt(0.5 * (a.var() + b.var())) + 1e-6)
    qa, qb = np.percentile(a, [25, 50, 75]), np.percentile(b, [25, 50, 75])
    iqr = 0.5 * ((qa[2] - qa[0]) + (qb[2] - qb[0])) + 1e-6
    return abs(qa[1] - qb[1]) / iqr


def run(sample):
    img, masks, meta = load(sample)
    tex = {w: tex_map(img, w) for w in WINS}
    classes = sorted({int(v) for m in masks for v in np.unique(m) if v})
    out = {}
    for band, zr, stat in itertools.product(BANDS, ZONES, ("mean", "median")):
        vals = {w: np.zeros(len(masks)) for w in WINS}
        tot = np.zeros(len(masks))
        for c in classes:
            fg = [m == c for m in masks]
            stack = np.stack(fg)
            dis = stack.any(0) & ~stack.all(0)
            if not dis.any():
                continue
            zone = ndi.binary_dilation(dis, ST, iterations=zr)
            area = np.mean([f.sum() for f in fg])
            for i, f in enumerate(fg):
                rin = f & ~ndi.binary_erosion(f, ST, iterations=band) & zone
                rout = ndi.binary_dilation(f, ST, iterations=band) & ~f & zone
                for w in WINS:
                    e = effect(tex[w][rin], tex[w][rout], stat)
                    if np.isfinite(e):
                        vals[w][i] += area * e
                tot[i] += area
        for w in WINS:
            out[(band, zr, stat, w)] = (vals[w] / np.maximum(tot, 1e-9)).tolist()
    slots = [cid.split("-")[1][0] for cid in meta["candidate_ids"]]
    return sample[0], slots, out


def rank(v):
    v = np.asarray(v)
    return np.array([(v < x).sum() + 0.5 * ((v == x).sum() - 1) for x in v]) / (len(v) - 1)


if __name__ == "__main__":
    recs = [s for s in samples(sys.argv[1]) if any(b in str(s[1]) for b in DEV)]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(run, recs))
    key = {r["image_id"]: r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8-sig"))}
    gis = [[key[n][x] for x in sl].index("proofread") for n, sl, _ in res]

    def top1(get):
        t = 0.0
        for (n, sl, d), gi in zip(res, gis):
            s = get(d); best = np.flatnonzero(s == s.max()); t += (gi in best) / len(best)
        return 100 * t / len(res)

    rows = []
    for k in res[0][2]:
        rows.append((top1(lambda d: np.asarray(d[k])), k))
    for band, zr, stat in itertools.product(BANDS, ZONES, ("mean", "median")):
        rows.append((top1(lambda d: sum(rank(d[(band, zr, stat, w)]) for w in WINS)),
                     (band, zr, stat, "multi")))
    rows.sort(key=lambda r: -r[0])
    print("current setting (band3, zone4, mean, w5):", round(top1(lambda d: np.asarray(d[(3, 4, "mean", 5)])), 1))
    for a, k in rows[:15]:
        print(f"{a:5.1f}  {k}")
    print("...median over all settings %.1f" % np.median([a for a, _ in rows]))
