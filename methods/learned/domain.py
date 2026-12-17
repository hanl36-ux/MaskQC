"""Training-domain check for the learned model.

A checkpoint only knows the kind of data it was trained on. A model trained on multi-class
SEM phase maps, for example, ranks binary fluorescence masks no better than chance. This
module stores a small profile of the training references and flags inputs that fall
outside it, so that method.py can fall back to a reference-free rule instead of returning
a learned score that has no support.

Features are computed per 2D plane at native resolution and summarised by the median:
  labels      number of distinct nonzero IDs
  foreground  fraction of foreground pixels
  objects     connected foreground regions per megapixel
  side        long side of the plane in pixels
An input is outside the domain when its dimensionality differs, when its label count is
outside the training range, or when any other feature is more than a factor `tolerance`
beyond the training range. The rule uses only the image and the candidate masks.
"""
import json
from pathlib import Path

import numpy as np

FEATURES = ("labels", "foreground", "objects", "side")
TOLERANCE = 2.0


def plane_features(mask):
    from scipy import ndimage
    m = np.asarray(mask)
    fg = m > 0
    labels = len(np.unique(m[fg])) if fg.any() else 0
    objects = ndimage.label(fg)[1] if fg.any() else 0
    return [float(labels), float(fg.mean()), objects / (m.size / 1e6), float(max(m.shape))]


def _planes(masks, max_slices):
    """Z indices used for a volume (evenly spaced slices with foreground), None for 2D."""
    if masks[0].ndim == 2:
        return [None]
    if __package__:
        from .dataset import pick_slices
    else:
        from dataset import pick_slices
    union = np.zeros(masks[0].shape[0], bool)
    for m in masks:
        union |= np.asarray(m).reshape(len(m), -1).any(1)
    return pick_slices(union, max_slices)


def features(masks, max_slices=16):
    """Median feature vector over planes and masks (a list of same-shape label maps)."""
    rows = [plane_features(m if z is None else m[z])
            for z in _planes(masks, max_slices) for m in masks]
    return [float(v) for v in np.median(np.asarray(rows), axis=0)]


def build_profile(pairs, max_slices=16, log=print):
    """Profile of the training references: dimensionality and per-feature min/max."""
    if __package__:
        from .dataset import read_reference
    else:
        from dataset import read_reference
    vectors, ndims = [], set()
    for p in pairs:
        try:
            mask = read_reference(p.mask)
        except Exception as e:  # unreadable references are skipped by training too
            log(f"Domain profile: skipped {Path(p.mask).name}: {e}")
            continue
        ndims.add(int(mask.ndim))
        vectors.append(features([mask], max_slices))
    if not vectors:
        return None
    v = np.asarray(vectors)
    return dict(features=list(FEATURES), ndim=sorted(ndims), min=v.min(0).tolist(),
                max=v.max(0).tolist(), n=len(vectors), tolerance=TOLERANCE)


def check(profile, masks, max_slices=16):
    """Return (inside, reasons, feature_dict). Without a profile everything is inside."""
    if not profile:
        return True, [], {}
    ndim = int(np.asarray(masks[0]).ndim)
    values = features(masks, max_slices)
    found = dict(zip(profile["features"], values))
    reasons = []
    if ndim not in profile["ndim"]:
        reasons.append(f"{ndim}D input, model trained on {'/'.join(map(str, profile['ndim']))}D data")
    tol = float(profile.get("tolerance", TOLERANCE))
    for name, value, lo, hi in zip(profile["features"], values, profile["min"], profile["max"]):
        if name == "labels":
            bad = not (lo <= value <= hi)
        else:
            bad = value < lo / tol or value > hi * tol
        if bad:
            reasons.append(f"{name} {value:.4g} outside training range {lo:.4g}-{hi:.4g}")
    return not reasons, reasons, found


def sidecar(weights):
    return Path(str(weights) + ".domain.json")


def read_profile(weights, meta):
    """Profile stored in the checkpoint, else in WEIGHTS.domain.json next to it, else None."""
    if meta.get("domain"):
        return meta["domain"]
    path = sidecar(weights)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def main(argv=None):
    """Write a profile next to an existing checkpoint: python domain.py MANIFEST WEIGHTS."""
    import argparse
    if __package__:
        from .dataset import read_manifest
    else:
        from dataset import read_manifest
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("manifest", help="Manifest CSV the checkpoint was trained on")
    ap.add_argument("weights", help="Checkpoint file (.pt)")
    ap.add_argument("--max-slices", type=int, default=16)
    a = ap.parse_args(argv)
    profile = build_profile(read_manifest(a.manifest), a.max_slices)
    if profile is None:
        raise SystemExit("No readable references in the manifest")
    sidecar(a.weights).write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
