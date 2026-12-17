"""External slice experiment. Fit image-only generators on the first two UroCell blocks."""

import argparse
import json
from pathlib import Path
import numpy as np
from .deep import tokens, Evidence
from .research import rank_scores, metrics, forest, forest_scores


def channels(img):
    from scipy.ndimage import gaussian_filter as blur, gaussian_laplace

    img = img.astype(np.float32)
    x = (img - img.mean()) / max(float(img.std()), 1e-6)
    features = [x]
    for scale in (1, 3, 7, 14):
        smooth = blur(x, scale)
        features.extend(
            [
                smooth,
                np.sqrt(np.maximum(blur(x * x, scale) - smooth * smooth, 0)),
                gaussian_laplace(x, scale) * scale**2,
            ]
        )
    return np.stack(features, axis=-1).reshape(-1, len(features))


def generators(train):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.metrics import precision_recall_curve

    rng = np.random.default_rng(857)
    samples = [[], []]
    for raw, ref in train:
        for i, z in enumerate(range(8, 256, 16)):
            ids = rng.choice(256**2, 4096, replace=False)
            samples[i % 2].append((channels(raw[:, :, z])[ids], ref[:, :, z].ravel()[ids]))
    (x, y), (v, t) = [[np.concatenate(a) for a in zip(*rows)] for rows in samples]
    for model in [
        GaussianNB(),
        LogisticRegression(max_iter=500),
        RandomForestClassifier(n_estimators=40, max_depth=12, random_state=857),
    ]:
        model.fit(x, y)
        p, r, thresholds = precision_recall_curve(t, model.predict_proba(v)[:, 1])
        f1 = 2 * p * r / np.maximum(1e-10, p + r)
        yield model, thresholds[np.argmax(f1[:-1])]


def main():
    import nibabel as nib

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "rules"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rules = json.loads(args.rules.read_text())
    train = np.load(args.rules.with_name("forest_training.npz"))
    xtrain = {w: train["x" + str(w)] for w in (36, 60)}
    trees = {
        k: forest(xtrain, train[k], np.ones(len(train[k]), bool)) for k in ("dice", "composite")
    }
    blocks = sorted((args.root / "mito/binary").glob("*.nii.gz"))
    if len(blocks) != 5:
        raise ValueError("Expected five UroCell mitochondrial blocks")

    def load(path):
        return np.asarray(nib.load(path).dataobj)

    def pair(path):
        raw = args.root / "data" / path.name
        # UroCell uses incompatible spacing magnitudes in its paired NIfTI
        # headers. Check corresponding voxel grids; never compare physical distances.
        a, b = nib.load(raw), nib.load(path)

        def directions(img):
            axes = img.affine[:3, :3]
            return axes / np.linalg.norm(axes, axis=0)

        if (
            a.shape != b.shape
            or a.shape != (256, 256, 256)
            or not np.allclose(directions(a), directions(b))
            or not np.allclose(a.affine[:3, 3], b.affine[:3, 3])
        ):
            raise ValueError("Unaligned reference")
        return load(raw), load(path) > 0

    models = list(generators(pair(path) for path in blocks[:2]))
    print("Thresholds", [float(t) for _, t in models], flush=True)
    cases = []
    for path in blocks[2:]:
        raw = load(args.root / "data" / path.name)
        for z in range(8, 256, 16):
            img = raw[:, :, z].astype(np.float32)
            x = channels(img)
            masks = [(model.predict_proba(x)[:, 1] >= t).reshape(img.shape) for model, t in models]
            img = (img - img.min()) / np.ptp(img)
            features = {}
            for width in (36, 60):
                evidence = Evidence(*tokens(img, width), img.shape)
                rows = []
                for m in masks:
                    if m.any() and not m.all():
                        d, _ = evidence.describe(m)
                        rows.append(d["features"] + d["layers"])
                    else:
                        rows.append([0.0] * 20)
                features[width] = np.array(rows)[None]
            valid = np.array([m.any() and not m.all() for m in masks])
            scores = {
                k: np.where(valid, rank_scores(features, rule)[0], -1).tolist()
                for k, rule in rules.items()
            }
            for k, tree in trees.items():
                scores["forest_" + k] = np.where(
                    valid, forest_scores(tree, features)[0], -1
                ).tolist()
            cases.append(dict(block=path.name, z=z, valid=valid.tolist(), scores=scores))
            np.save(args.out / f"{path.name}-{z}.npy", masks)
            print(path.name, z, flush=True)
    (args.out / "predictions.json").write_text(json.dumps(cases, allow_nan=False))
    # Test references first accessed after every ranking has been recorded.
    for path in blocks[2:]:
        _, ref = pair(path)
        for row in cases:
            if row["block"] != path.name:
                continue
            z = row["z"]
            gt = ref[:, :, z]
            masks = np.load(args.out / f"{path.name}-{z}.npy")
            row["dice"] = [float(2 * (m & gt).sum() / max(1, m.sum() + gt.sum())) for m in masks]
            row["reference_pixels"] = int(gt.sum())
    (args.out / "external.json").write_text(json.dumps(cases, allow_nan=False))
    d = np.array([r["dice"] for r in cases])
    print("Means", d.mean(0), "oracle", d.max(1).mean())
    for k in cases[0]["scores"]:
        s = np.array([r["scores"][k] for r in cases])
        print(k, metrics(s, d, d))


if __name__ == "__main__":
    main()
