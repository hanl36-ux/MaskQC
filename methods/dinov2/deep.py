"""Experimental two-dimensional DINOv2 ranking. No labels or identifiers as inputs."""

import numpy as np
from . import encoder
from .spatial import _overlaps


def tokens(image, width=60):
    """Shared patch grid and final-block head-mean attention conditional on other patches."""
    import torch
    from torch.nn import functional as F

    if image.ndim != 2 or not np.isfinite(image).all() or np.ptp(image) == 0:
        raise ValueError("A nonconstant, finite image is required")
    size = tuple(max(2, round(width * n / max(image.shape))) * encoder.PATCH for n in image.shape)
    model = encoder.load_model()
    layers = encoder.encode_layers(model, image, size, range(1, 12))
    with torch.inference_mode():
        # Reconstruct the true query/key projections from block 11 output.
        # Conditional softmax omits self and CLS. No dropout at inference.
        block = model.encoder.layer[-1]
        attn = block.attention.attention
        x = block.norm1(torch.from_numpy(layers[11]).reshape(-1, encoder.DIM))

        def project(layer):
            return layer(x).reshape(len(x), attn.num_attention_heads, -1).transpose(0, 1)

        q, k = project(attn.query), project(attn.key)
        attention = torch.zeros(len(x), len(x))
        for a, b in zip(q, k):
            logits = a @ b.T / a.shape[-1] ** 0.5
            logits.fill_diagonal_(-torch.inf)
            attention += logits.softmax(-1) / len(q)
        unit = torch.stack([F.normalize(torch.from_numpy(layers[i]), dim=-1) for i in range(1, 13)])
        return unit.numpy(), attention.numpy()


NAMES = (
    "edge",
    "separation",
    "coherence",
    "predictability",
    "attention",
    "graph",
    "agreement",
    "local",
)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class Evidence:
    """All image-dependent calculations are shared, including spatial folds and graphs."""

    def __init__(self, features, attention, shape):
        from scipy.sparse import csr_matrix
        from .shared import neighbors

        _, h, w, dim = features.shape
        n = h * w
        if features.shape != (12, h, w, 384) or attention.shape != (n, n):
            raise ValueError("Incorrect DINO grid")
        self.shape = shape
        self.grid = (h, w)
        self.ay, self.ax = [
            _overlaps(a, b * encoder.PATCH) * (b / a) for a, b in zip(shape, self.grid)
        ]
        self.f = features[-1].reshape(n, dim)
        self.mid = features[5].reshape(n, dim)
        self.attention = attention
        y, x = np.indices(self.grid)
        self.folds = ((y // 5 + 2 * (x // 5)) % 4).ravel()
        self.near = neighbors(features[-1])
        # Directed, nonnegative cosine kNN affinity, symmetrized before normalized cut.
        k = min(12, n - 1)
        sim = self.mid @ self.mid.T
        np.fill_diagonal(sim, -np.inf)
        nn = np.argpartition(sim, -k, axis=1)[:, -k:]
        weights = np.exp((np.take_along_axis(sim, nn, axis=1) - 1) / 0.1)
        graph = csr_matrix(
            (weights.ravel(), (np.repeat(np.arange(n), k), nn.ravel())), shape=(n, n)
        )
        self.graph = graph + graph.T
        self.degree = np.asarray(self.graph.sum(axis=1)).ravel()
        grid = np.arange(n).reshape(h, w)
        self.i = np.r_[grid[:-1].ravel(), grid[:, :-1].ravel()]
        self.j = np.r_[grid[1:].ravel(), grid[:, 1:].ravel()]
        # Edge vectors at all 12 depths.
        self.edges = []
        for f in features:
            a = f.reshape(n, dim)
            distance = np.maximum(0, 1 - np.einsum("ij,ij->i", a[self.i], a[self.j]))
            self.edges.append(distance / max(1e-8, np.linalg.norm(distance)))
        self.edges = np.stack(self.edges)

    def coverage(self, region):
        return np.clip(self.ay @ region.astype(np.float32) @ self.ax.T, 0, 1).ravel()

    def region(self, p):
        outside = 1 - p
        if min(p.sum(), outside.sum()) < 1e-5:
            raise ValueError("Insufficient foreground or background")
        delta = np.abs(p[self.i] - p[self.j])
        layer = self.edges @ _unit(delta)
        fg = (p @ self.f) / p.sum()
        bg = (outside @ self.f) / outside.sum()
        separation = 1 - _unit(fg) @ _unit(bg)
        coherence = np.linalg.norm(fg)
        # Patch classifications are computed from other spatial blocks.
        margin = np.zeros_like(p)
        for fold in range(4):
            test = self.folds == fold
            a, b = p[~test], outside[~test]
            if min(a.sum(), b.sum()) > 1e-5:
                train = self.mid[~test]
                axis = _unit(a @ train) - _unit(b @ train)
                margin[test] = self.mid[test] @ axis
        predictive = (p / p.sum() - outside / outside.sum()) @ margin
        att = (p / p.sum() - outside / outside.sum()) @ (self.attention @ p)
        gp = self.graph @ p
        graph = (p / (p @ self.degree) - outside / (outside @ self.degree)) @ gp
        agreement = layer.mean() - layer.std()
        estimate = p[self.near].mean(axis=1)
        error = np.abs(estimate - p)
        mass = np.bincount(np.r_[self.i, self.j], weights=np.tile(delta, 2), minlength=len(p))
        local = 1 - mass @ error / max(mass.sum(), 1e-8)
        risk = np.clip(error + np.maximum(0, (1 - 2 * p) * margin), 0, 1)
        return (
            np.array([layer[0], separation, coherence, predictive, att, graph, agreement, local]),
            layer,
            risk,
        )

    def describe(self, mask):
        if mask.shape != self.shape or mask.dtype.kind not in "biu" or mask.min() < 0:
            raise ValueError("Expected aligned integer semantic labels")
        labels = [int(k) for k in np.unique(mask) if k]
        if not labels:
            raise ValueError("Empty mask")
        rows, layers, risks = zip(*(self.region(self.coverage(mask == k)) for k in labels))
        average = np.mean(rows, axis=0)
        risk = np.max(risks, axis=0).reshape(self.grid)
        y, x = np.unravel_index(np.argmax(risk), self.grid)
        box = [
            int(v * s / g) for v, s, g in zip((y, x, y + 1, x + 1), self.shape * 2, self.grid * 2)
        ]
        return dict(
            features=average.tolist(),
            layers=np.mean(layers, axis=0).tolist(),
            peak_yxyx=box,
            risk=float(risk.max()),
            labels=labels,
        ), risk


def compare(a, b, distance=3):
    """Macro foreground Dice, boundary F1 and worst class area error (pixels)."""
    from scipy.ndimage import binary_erosion, maximum_filter

    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Expected aligned 2D masks")
    rows = []
    for label in np.union1d(a, b):
        if not label:
            continue
        x, y = a == label, b == label
        nx, ny = int(x.sum()), int(y.sum())
        dx = x & ~binary_erosion(x)
        dy = y & ~binary_erosion(y)
        radius = 2 * distance + 1
        px = np.count_nonzero(dx & maximum_filter(dy, radius)) / max(1, dx.sum())
        py = np.count_nonzero(dy & maximum_filter(dx, radius)) / max(1, dy.sum())
        rows.append(
            (
                2 * np.count_nonzero(x & y) / (nx + ny),
                2 * px * py / max(px + py, 1e-12),
                abs(nx - ny) / max(nx, ny),
            )
        )
    if not rows:
        raise ValueError("No foreground evidence")
    dice, boundary, area = np.array(rows).T
    return float(dice.mean()), float(boundary.mean()), float(area.max())


def equivalence(a, b):
    """Exploratory tolerances only, not validated for biological interchangeability."""
    dice, boundary, area = compare(a, b)
    if dice >= 0.99 and boundary >= 0.95 and area <= 0.02:
        return "equivalent"
    if dice >= 0.95 and boundary >= 0.80 and area <= 0.10:
        return "similar"
    return "different"


def decision(scores, masks, margin=0.12, rates=None, compare_fn=equivalence):
    """No comparison among runners-up. Never alter ranking or break a tie by order."""
    scores = np.asarray(scores, float)
    if scores.shape != (len(masks),) or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per mask")
    lead = scores.max() - scores
    best = np.flatnonzero(lead <= 1e-12).tolist()
    contenders = np.flatnonzero(lead <= margin + 1e-12).tolist()
    pairs = [(i, j) for i in best for j in contenders if i != j and (j not in best or i < j)]
    summary = dict(best=best, competitors=contenders, confidence=None)
    if not pairs:
        return dict(summary, status="clear", comparison=[])
    order = ["equivalent", "similar", "different"]
    comparisons = [(i, j, compare_fn(masks[i], masks[j])) for i, j in pairs]
    status = max((v for _, _, v in comparisons), key=order.index)
    if rates is not None:
        summary["confidence"] = rates.get(status)
    return dict(summary, status=status, comparison=comparisons)


def standardized(x):
    """Within-image differences in SD units, clipped implicitly for three candidates."""
    return (x - x.mean(axis=-2, keepdims=True)) / np.maximum(x.std(axis=-2, keepdims=True), 1e-7)


def joint(x, selected=None):
    """Relative, bounded composite. No standard deviation across images or truth input."""
    if selected is not None:
        x = x[..., list(selected)]
    return np.clip(0.5 + standardized(x).mean(axis=-1) / 3, 0, 1)


def assess(image, masks, width=60, selected=None, margin=0.12):
    """Single-image SEM research API. Returns scores, flags and grid-level risk."""
    if len(masks) < 2:
        raise ValueError("A comparison requires at least two candidates")
    evidence = Evidence(*tokens(image, width), image.shape)
    records, maps = zip(*(evidence.describe(m) for m in masks))
    x = np.asarray([r["features"] for r in records])
    scores = joint(x, selected)
    return dict(
        scores=scores.tolist(),
        records=records,
        maps=maps,
        flags=conflicts(x),
        decision=decision(scores, masks, margin),
    )


def conflicts(x):
    """Mark dimensions differing by >=2 within-image SDs. Diagnostic, not significance."""
    z = standardized(x)
    return [
        dict(dimension=NAMES[k], higher=int(i), lower=int(j), gap=float(z[i, k] - z[j, k]))
        for k in range(len(NAMES))
        for i in range(len(x))
        for j in range(len(x))
        if z[i, k] - z[j, k] >= 2
    ]
