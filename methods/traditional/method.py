"""Traditional (image-feature) quality scorer for MaskQC.

Idea
----
Candidate masks for one image usually agree almost everywhere. The useful
evidence sits where they disagree, so every image feature is measured inside a
"disputed zone": pixels where the candidates do not all give the same answer
for a class, widened by a few pixels. Inside that zone we ask, for each
candidate and each foreground class:

1. boundary   - does the candidate's boundary sit on strong, locally normalised
                image gradients, compared with pixels just beside it?
2. contrast   - do pixels just inside and just outside its boundary differ in
                intensity (effect size)?
3. texture    - do they differ in local texture (local standard deviation)?
4. agreement  - mean Dice with the OTHER candidates (the candidate itself is
                excluded).
5. fragmentation - number of small stray pieces plus holes (fewer is better);
                generic, no assumption about object shape.

Classes are combined with an area-weighted mean (fragmentation is summed).
Within one image each feature is turned into a rank score in [0, 1] (best
candidate 1, worst 0, ties shared) and the rank scores are combined with fixed
weights (WEIGHTS below), selected on a development split only.

3D volumes: image features are measured on up to MAX_SLICES evenly spaced Z
slices that contain foreground, plus a 3D continuity feature (mean IoU between
neighbouring slices); all are reported in details. The 3D score uses
WEIGHTS_3D (agreement-led), because on annotated cryoET volumes the image
features did not beat a random pick. Spacing is not used: voxel units.

Heatmaps: for each candidate, the fraction of other candidates that disagree
with it at each pixel, lightly smoothed. Higher means more suspicious.

Limitations: agreement can reward an error shared by several candidates; the
image features assume boundaries are visible as intensity or texture changes;
nothing here is calibrated across images, so compare scores within an image.
"""
import numpy as np

# Weights were chosen on the SEM development split only (batches 01-03, 75 images):
# the mean of all weightings on a 0.1 grid within 2 points of the best dev top-1,
# exactly as output by methods/traditional/experiments/select_weights.py.
# Dev 57/75 (76.0%); held-out SEM batches 04-07: 56/94 (59.6%), no ties.
# An earlier set (0.08/0.09/0.65/0.06/0.12) scored 57/94 but could not
# be reproduced from the documented procedure, so it was replaced by these values.
# Texture carries most of the signal. Reproduction: methods/traditional/experiments/.
WEIGHTS = {"boundary": 0.069, "contrast": 0.092, "texture": 0.646, "agreement": 0.054,
           "fragmentation": 0.138}
SMALL_PIECE = 200             # components smaller than this many pixels count as fragments
# Volumes use different weights. On the 5 annotated cryoET volumes (8 candidates
# each) the image features did not beat a random pick, while agreement alone came
# within 0.007 Dice of the best candidate on average. Agreement carries the score;
# the boundary feature only breaks ties (e.g. two candidates, where agreement is
# equal by construction). This was observed on those 5 volumes, with no separate
# held-out set. sCT (2 annotated volumes) was evaluated afterwards with these weights
# unchanged: mean Dice gap 0.033 vs 0.054 random. See methods/traditional/experiments/.
WEIGHTS_3D = {"agreement": 0.95, "boundary": 0.05}
SIGMAS = (1.0, 2.0, 4.0)      # gradient scales in pixels
LOCAL_NORM_SIGMA = 15.0       # window for local gradient normalisation
ZONE_RADIUS = 8               # widening of the disputed zone
BAND = 5                      # width of inside/outside bands in pixels
TEXTURE_WINDOWS = (3, 5, 9, 15)  # local-std windows; texture = mean rank over windows
# ZONE_RADIUS, BAND and multi-window texture were chosen on the SEM dev split
# (methods/traditional/experiments/sweep_texture.py): every multi-window setting scored 68-71% dev top-1.
MIN_PIXELS = 5                # minimum pixels for a band statistic
MAX_SLICES = 12


def _labels_for(masks, metadata):
    """Foreground classes to score. Binary/instance masks become one class."""
    kind = metadata.get("mask_type", "binary")
    if kind == "semantic":
        ids = set()
        for m in masks:
            ids.update(int(v) for v in np.unique(m) if v != 0)
        return kind, sorted(ids)
    return kind, [1]


def _class_mask(m, cls, kind):
    return (m == cls) if kind == "semantic" else (m > 0)


def _image_maps(img, ndi):
    grad = np.zeros_like(img)
    for s in SIGMAS:
        g = ndi.gaussian_gradient_magnitude(img, s) * s  # scale-normalised
        np.maximum(grad, g, out=grad)
    local = ndi.gaussian_filter(grad, LOCAL_NORM_SIGMA)
    grad_n = grad / (local + 1e-6)
    textures = {}
    for w in TEXTURE_WINDOWS:
        mean = ndi.uniform_filter(img, w)
        sq = ndi.uniform_filter(img * img, w)
        textures[w] = np.sqrt(np.clip(sq - mean * mean, 0, None))
    return grad_n, textures


def _effect(a, b):
    if a.size < MIN_PIXELS or b.size < MIN_PIXELS:
        return np.nan
    pooled = np.sqrt(0.5 * (a.var() + b.var())) + 1e-6
    return abs(a.mean() - b.mean()) / pooled


def _dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def _slice_features(img, slices, kind, classes, ndi):
    """Raw features for one 2D slice. Returns dict of (n,) arrays and weights."""
    n = len(slices)
    grad_n, textures = _image_maps(img, ndi)
    struct = ndi.generate_binary_structure(2, 1)
    keys = [k for k in WEIGHTS if k != "texture"] + [f"texture_w{w}" for w in TEXTURE_WINDOWS]
    feats = {k: np.zeros(n) for k in keys}
    total = np.zeros(n)  # accumulated class weights per candidate
    for cls in classes:
        fg = [_class_mask(m, cls, kind) for m in slices]
        area = np.mean([f.sum() for f in fg])
        if area == 0:
            continue
        stack = np.stack(fg)
        disputed = stack.any(0) & ~stack.all(0)
        zone = ndi.binary_dilation(disputed, struct, iterations=ZONE_RADIUS) if disputed.any() else None
        for i, f in enumerate(fg):
            others = [g for j, g in enumerate(fg) if j != i]
            agree = np.mean([_dice(f, g) for g in others]) if others else np.nan
            inner = f & ~ndi.binary_erosion(f, struct, iterations=1)
            ring_in = f & ~ndi.binary_erosion(f, struct, iterations=BAND)
            ring_out = ndi.binary_dilation(f, struct, iterations=BAND) & ~f
            near = ndi.binary_dilation(inner, struct, iterations=BAND + 2) & \
                ~ndi.binary_dilation(inner, struct, iterations=2)
            if zone is not None:
                sel = [inner & zone, near & zone, ring_in & zone, ring_out & zone]
                if min(s.sum() for s in sel) < MIN_PIXELS:
                    sel = [inner, near, ring_in, ring_out]
            else:
                sel = [inner, near, ring_in, ring_out]
            b_on, b_near, r_in, r_out = sel
            if b_on.sum() >= MIN_PIXELS and b_near.sum() >= MIN_PIXELS:
                boundary = grad_n[b_on].mean() / (grad_n[b_near].mean() + 1e-6)
            else:
                boundary = np.nan
            contrast = _effect(img[r_in], img[r_out])
            tex = {f"texture_w{w}": _effect(t[r_in], t[r_out]) for w, t in textures.items()}
            lab, ncomp = ndi.label(f)
            pieces = (np.bincount(lab.ravel())[1:] < SMALL_PIECE).sum() if ncomp else 0
            holes = ndi.label(ndi.binary_fill_holes(f) & ~f)[1]
            frag = -float(pieces + holes)  # fewer stray pieces and holes is better
            vals = dict(boundary=boundary, contrast=contrast, agreement=agree,
                        fragmentation=frag, **tex)
            for k, v in vals.items():
                if np.isfinite(v):
                    # fragmentation is a count, so it is summed, not area-weighted
                    feats[k][i] += v if k == "fragmentation" else area * v
            total[i] += area
    for k in feats:
        if k == "fragmentation":
            feats[k] = np.where(total > 0, feats[k], np.nan)
        else:
            feats[k] = np.where(total > 0, feats[k] / np.maximum(total, 1e-9), np.nan)
    return feats


def _rank_scores(values):
    """Map raw values to [0,1] within the image: best 1, worst 0, ties averaged."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    out = np.full(n, 0.5)
    ok = np.isfinite(v)
    if ok.sum() < 2 or np.allclose(v[ok], v[ok][0]):
        return out
    order = v[ok]
    ranks = np.array([(order < x).sum() + 0.5 * ((order == x).sum() - 1) for x in order])
    out[ok] = ranks / (ok.sum() - 1)
    out[~ok] = 0.0
    return out


def _squash(values, feature):
    """Single-candidate fallback: absolute value mapped into [0,1]."""
    v = float(values[0]) if np.isfinite(values[0]) else 0.0
    if feature == "agreement":
        return np.array([0.5])
    if feature == "boundary":
        v = max(v - 1.0, 0.0)  # ratio above 1 means boundary beats neighbours
    if feature == "fragmentation":
        return np.array([1.0 / (1.0 - min(v, 0.0))])  # 0 fragments -> 1
    return np.array([v / (1.0 + v)])


def _heatmaps(masks, kind, ndi):
    n = len(masks)
    if n < 2:
        return [np.zeros(masks[0].shape, np.float32)]
    labels = np.stack([np.asarray(m) if kind == "semantic" else (np.asarray(m) > 0) for m in masks])
    out = []
    for i in range(n):
        dis = np.zeros(masks[0].shape, np.float32)
        for j in range(n):
            if j != i:
                dis += (labels[i] != labels[j])
        dis /= (n - 1)
        if dis.any():
            dis = ndi.gaussian_filter(dis, 1.0)
            dis = np.clip(dis / max(dis.max(), 1e-6), 0, 1).astype(np.float32)
        out.append(dis)
    return out


def _continuity(masks, kind, classes, z_index):
    vals = []
    for m in masks:
        per = []
        for cls in classes:
            fg = _class_mask(np.asarray(m), cls, kind)
            for a, b in zip(z_index[:-1], z_index[1:]):
                u = np.logical_or(fg[a], fg[b]).sum()
                if u:
                    per.append(np.logical_and(fg[a], fg[b]).sum() / u)
        vals.append(np.mean(per) if per else np.nan)
    return np.array(vals)


def evaluate(image, masks, metadata):
    try:
        from scipy import ndimage as ndi
    except ImportError:
        return dict(method="traditional", available=False, scores=None, heatmaps=None,
                    details={"reason": "scipy is not installed"})
    n = len(masks)
    img = np.asarray(image, dtype=np.float32)
    kind, classes = _labels_for(masks, metadata)
    details = {"mask_type": kind, "classes": classes, "weights": dict(WEIGHTS),
               "class_aggregation": "area-weighted mean over foreground classes"}
    if not classes:
        return dict(method="traditional", available=True, scores=[0.5] * n,
                    heatmaps=[None] * n, details=dict(details, note="all candidates empty"))

    if img.ndim == 2:
        feats = _slice_features(img, [np.asarray(m) for m in masks], kind, classes, ndi)
        weights = dict(WEIGHTS)
        details["slices"] = None
    else:
        fg_any = np.zeros(img.shape[0], bool)
        for m in masks:
            fg_any |= np.asarray(m).reshape(img.shape[0], -1).any(1)
        z = np.flatnonzero(fg_any)
        if z.size == 0:
            z = np.arange(img.shape[0])
        pick = np.unique(z[np.linspace(0, z.size - 1, min(MAX_SLICES, z.size)).round().astype(int)])
        per = [_slice_features(img[k], [np.asarray(m)[k] for m in masks], kind, classes, ndi) for k in pick]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                feats = {k: np.nanmean(np.stack([p[k] for p in per]), 0) for k in per[0]}
        feats["continuity"] = _continuity(masks, kind, classes, z)
        weights = dict(WEIGHTS_3D)
        details["slices"] = [int(k) for k in pick]
        details["voxel_units"] = "features use voxel units; spacing ignored"

    tex_keys = [f"texture_w{w}" for w in TEXTURE_WINDOWS]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            feats["texture"] = np.nanmean(np.stack([feats[k] for k in tex_keys]), 0)

    # Every feature is reported in details; only those in `weights` enter the score.
    reported = list(WEIGHTS) + (["continuity"] if "continuity" in feats else [])
    parts = {}
    for k in reported:
        if k == "texture" and n > 1:
            parts[k] = np.mean([_rank_scores(feats[t]) for t in tex_keys], 0)  # multi-scale
        else:
            parts[k] = _rank_scores(feats[k]) if n > 1 else _squash(feats[k], k)
    total = sum(weights.values())
    score = np.zeros(n)
    for k, w in weights.items():
        score += (w / total) * parts[k]
    # round away float noise from normalising weights that do not sum exactly to 1
    score = np.round(np.clip(np.nan_to_num(score, nan=0.0), 0.0, 1.0), 12)
    details["weights"] = dict(weights)

    ids = metadata.get("candidate_ids") or list(range(n))
    details["raw_features"] = {str(ids[i]): {k: (None if not np.isfinite(feats[k][i]) else float(feats[k][i]))
                                             for k in reported} for i in range(n)}
    details["feature_scores"] = {str(ids[i]): {k: float(parts[k][i]) for k in reported} for i in range(n)}

    heat = _heatmaps(masks, kind, ndi)
    return dict(method="traditional", available=True, scores=[float(s) for s in score],
                heatmaps=heat, details=details)
