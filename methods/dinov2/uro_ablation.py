"""Prespecified secondary checks for SEM ablations. No UroCell test labels."""

from pathlib import Path
import argparse
import numpy as np
from .deep import Evidence, tokens
from .research import forest, forest_scores


def main():
    import nibabel as nib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--block", type=int, required=True, choices=[0, 1, 2])
    args = parser.parse_args()
    data = np.load(args.folder / "forest_training.npz")
    tests = dict(
        no_agreement=np.delete(np.arange(20), 6), no_layers=np.arange(8), full=np.arange(20)
    )
    models = {
        k: forest(
            {w: data["x" + str(w)][:, :, idx] for w in (36, 60)},
            data["dice"],
            np.ones(len(data["dice"]), bool),
        )
        for k, idx in tests.items()
    }
    path = sorted((args.root / "mito/binary").glob("*.nii.gz"))[2 + args.block]
    raw = np.asarray(nib.load(args.root / "data" / path.name).dataobj)
    out = args.folder / "external"
    for z in range(8, 256, 16):
        masks = np.load(out / f"{path.name}-{z}.npy")
        img = raw[:, :, z].astype(np.float32)
        img = (img - img.min()) / np.ptp(img)
        x = {}
        valid = np.array([m.any() and not m.all() for m in masks])
        for w in (36, 60):
            ev = Evidence(*tokens(img, w), img.shape)
            rows = []
            for m, ok in zip(masks, valid):
                if ok:
                    r, _ = ev.describe(m)
                    rows.append(r["features"] + r["layers"])
                else:
                    rows.append([0.0] * 20)
            x[w] = np.asarray(rows)[None]
        scores = {
            k: np.where(
                valid, forest_scores(models[k], {w: a[:, :, idx] for w, a in x.items()})[0], -1
            )
            for k, idx in tests.items()
        }
        np.savez(out / f"{path.name}-{z}.npz", **scores)
        print(path.name, z, flush=True)


if __name__ == "__main__":
    main()
