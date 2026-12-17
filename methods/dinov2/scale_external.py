"""External 3D generator controls. No test label is used to create predictions."""

import numpy as np

TRAIN = (22, 24, 25, 26, 27)
VALID = (28, 29)
TEST = (10, 12, 13, 14, 16, 17, 18, 19, 20, 21)
CT_IDS = ["naive_bayes", "logistic", "random_forest"]
ET_IDS = ["dark", "dark_local", "bright_local"]


def ct_read(root, index, truth=False):
    import nibabel as nib

    name = f"spleen_{index}.nii.gz"
    raw = nib.load(root / "imagesTr" / name)
    if nib.aff2axcodes(raw.affine) != ("R", "A", "S"):
        raise ValueError("CT coordinate features require RAS")
    if not truth:
        return raw.get_fdata(dtype=np.float32).T
    ref = nib.load(root / "labelsTr" / name)
    if not np.allclose(raw.affine, ref.affine) or raw.shape != ref.shape:
        raise ValueError("CT image and reference grids disagree")
    return np.asarray(ref.dataobj).T > 0


def ct_design(raw):
    """Simple spatial and intensity baselines on a 4x4 in-plane grid."""
    from scipy.ndimage import gaussian_filter

    z, y, x = raw.shape
    hu = np.clip(raw, -150, 350).reshape(z, y // 4, 4, x // 4, 4).mean((2, 4)) / 100
    axes = np.indices(hu.shape, dtype=np.float32)
    features = [hu, hu**2]
    for a, n in zip(axes, hu.shape):
        u = a / n - 0.5
        features.extend([u, u**2])
    for s in (1, 4):
        smooth = gaussian_filter(hu, (0.5, s, s))
        features.extend([smooth, gaussian_filter(hu**2, (0.5, s, s)) - smooth**2])
    return np.stack(features, axis=-1).reshape(-1, len(features))


def ct_models(root):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_recall_curve
    from sklearn.naive_bayes import GaussianNB

    rng = np.random.default_rng(47)

    def examples(indices):
        samples = []
        for index in indices:
            x = ct_design(ct_read(root, index))
            y = ct_read(root, index, True)[:, 2::4, 2::4].ravel()
            ids = rng.choice(len(y), 60000, replace=False)
            samples.append((x[ids], y[ids]))
        return [np.concatenate(a) for a in zip(*samples)]

    x, y = examples(TRAIN)
    v, t = examples(VALID)
    models = [
        GaussianNB(),
        LogisticRegression(max_iter=500),
        RandomForestClassifier(n_estimators=24, max_depth=12, random_state=47),
    ]
    for model in models:
        model.fit(x, y)
        p, r, thresholds = precision_recall_curve(t, model.predict_proba(v)[:, 1])
        f1 = 2 * p * r / np.maximum(1e-10, p + r)
        yield model, thresholds[f1[:-1].argmax()]


def ct_masks(raw, models):
    x = ct_design(raw)
    for model, threshold in models:
        pred = model.predict_proba(x)[:, 1] >= threshold
        yield pred.reshape(len(raw), 128, 128).repeat(4, axis=1).repeat(4, axis=2)


def et_read(root, truth=False):
    from tifffile import imread

    prefix = "annotation/Membrane/membrane" if truth else "tomogram/tomogram"
    paths = [str(root / f"{prefix}{i:03}.tiff") for i in range(1, 240)]
    stack = imread(paths)
    if stack.shape != (239, 1173, 1214):
        raise ValueError("Incomplete Dragonfly stack")
    return stack > 0 if truth else stack.astype(np.float32) / 65535


def et_masks(raw):
    """Three unsupervised density baselines, no annotation-dependent cropping."""
    from scipy.ndimage import gaussian_filter

    smooth = gaussian_filter(raw, (1, 2, 2))
    yield smooth < np.quantile(smooth[::3, ::4, ::4], 0.01)
    residual = smooth - gaussian_filter(raw, (2, 7, 7))
    low, high = np.quantile(residual[::3, ::4, ::4], [0.01, 0.99])
    yield residual < low
    yield residual > high
