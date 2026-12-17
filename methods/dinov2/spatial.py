"""Patch geometry and image evidence. Coordinates are always (y, x)."""
from functools import lru_cache

import numpy as np

from .encoder import PATCH, encode

SIGMA = 5.0
REGION_WEIGHT = 0.25


@lru_cache(maxsize=40)
def _blur_matrix(length):
    """One-dimensional Gaussian operator for a patch grid."""
    radius = int(4 * SIGMA)
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / SIGMA) ** 2)
    # Filtering the identity gives the linear operator with reflected endpoints.
    basis = np.pad(np.eye(length), ((radius, radius), (0, 0)), mode="symmetric")
    windows = np.lib.stride_tricks.sliding_window_view(basis, len(kernel), axis=0)
    return (windows @ (kernel / kernel.sum())).astype(np.float32)


def _residual(a):
    # Spatial smoothing only. Never mix the 384 feature channels.
    y, x = map(_blur_matrix, a.shape[:2])
    return a - np.einsum("ij,jk...,lk->il...", y, a, x, optimize=True)


def _overlaps(length, resized):
    # Exact intersection lengths in source pixels. The last cell can be partial.
    edges = np.arange(0, resized + PATCH, PATCH) * (length / resized)
    return np.diff(np.clip(edges[:, None] - np.arange(length), 0, 1), axis=0).astype(np.float32)


def _near(values):
    """3x3 maximum, without wrapping across image borders."""
    padded = np.pad(values, 1, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).max(axis=(-2, -1))


def _cos(a, b):
    if a is None or b is None:
        return None
    return float(np.clip(a @ b, -1, 1))


def _pool(features, weights):
    vector = np.einsum("hwc,hw->c", features, weights)
    length = np.linalg.norm(vector)
    return vector / length if length > 1e-7 else None


def _region_weights(p, valid, mass):
    """Split a soft mask into disjoint inner, interface and exterior supports."""
    inside, outside = p >= 0.9, p <= 0.1
    interface = ~(inside | outside)
    # A boundary can pass exactly between two pure patches. Include both
    # endpoints of such an edge without counting them in either prototype.
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        crossing = (inside[a] & outside[b]) | (outside[a] & inside[b])
        interface[a] |= crossing
        interface[b] |= crossing
    interface &= mass > 1e-5
    band = _near(_near(interface)) & ~interface
    return (valid * p * inside * band, mass * interface, valid * (1 - p) * outside * band)


class View:
    """One shared image encoding, coverage projection and patch-neighbour distances."""

    def __init__(self, model, image, box, *, zoom=False):
        y, x, bottom, right = box
        tile = image[y:bottom, x:right]
        h, w = tile.shape
        target = 392 if zoom else min(518, max(448, h, w))
        scale = target / max(h, w)
        rh, rw = max(1, round(h * scale)), max(1, round(w * scale))
        self._setup(box, (rh, rw), *encode(model, tile, (rh, rw)))

    @classmethod
    def from_grid(cls, early, final, shape):
        """Use an already encoded full image with no padding."""
        if early.shape != final.shape or early.ndim != 3:
            raise ValueError("Inconsistent patch grids")
        view = cls.__new__(cls)
        view._setup((0, 0, *shape), tuple(n * PATCH for n in early.shape[:2]), early, final)
        return view

    def _setup(self, box, resized, early, features):
        y, x, bottom, right = box
        h, w = bottom - y, right - x
        rh, rw = resized
        self.features = features
        self.ay = _overlaps(h, rh)
        self.ax = _overlaps(w, rw)
        self.area = np.outer(self.ay.sum(1), self.ax.sum(1))
        self.valid = self.area * (rh * rw / (h * w * PATCH**2))
        self.weights = self.valid / self.valid.sum()
        residual = _residual(early)
        self.centered = residual - np.einsum("hwc,hw->c", residual, self.weights)
        self.variance = np.einsum("hwc,hwc,hw->", self.centered, self.centered, self.weights)
        unit = early / np.maximum(np.linalg.norm(early, axis=-1, keepdims=True), 1e-8)
        self.iy = np.floor((np.arange(h) + 0.5) * rh / (h * PATCH)).astype(int)
        self.ix = np.floor((np.arange(w) + 0.5) * rw / (w * PATCH)).astype(int)
        self.roi = np.s_[y:bottom, x:right]
        self.geometry = dict(box_yxyx=list(box), resized_yx=[rh, rw],
                             pad_bottom_right=[-rh % PATCH, -rw % PATCH],
                             grid_yx=list(self.area.shape))
        self.pairs = []
        for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
            cos = np.einsum("ijk,ijk->ij", unit[a], unit[b])
            self.pairs.append((a, b, np.clip((1 - cos) / 2, 0, 1),
                               np.minimum(self.valid[a], self.valid[b])))

    def project(self, region):
        # Area coverage, not interpolated integer IDs. Ignore padded pixels.
        counts = self.ay @ region[self.roi].astype(np.float32) @ self.ax.T
        return np.clip(counts / self.area, 0, 1)

    def foreground(self, p):
        """A last-layer prototype, retained only until the next plane."""
        return _pool(self.features, self.valid * p)

    def peak(self, risk):
        """Original-image coordinates, also available without a dense heatmap."""
        # On very small upsampled images a grid cell can lack a pixel center.
        if len(self.iy) < risk.shape[0] or len(self.ix) < risk.shape[1]:
            visible = np.zeros_like(risk)
            visible[np.ix_(self.iy, self.ix)] = risk[np.ix_(self.iy, self.ix)]
            risk = visible
        if not risk.any():
            return None
        y, x = np.unravel_index(risk.argmax(), risk.shape)
        y0, x0, _, _ = self.geometry["box_yxyx"]
        top, bottom = np.searchsorted(self.iy, [y, y + 1]) + y0
        left, right = np.searchsorted(self.ix, [x, x + 1]) + x0
        return dict(box_yxyx=list(map(int, (top, left, bottom, right))),
                    risk=float(risk[y, x]))

    def measure(self, p):
        """Combine coverage, local transitions and three-region cosine separation."""
        mass = np.zeros_like(p)
        evidence = np.zeros_like(p)
        for a, b, distance, weight in self.pairs:
            jump = np.abs(p[a] - p[b]) * weight
            for index in (a, b):
                mass[index] += jump
                evidence[index] += jump * distance
        wi, wb, wo = _region_weights(p, self.valid, mass)
        core, boundary, outer = (_pool(self.features, w) for w in (wi, wb, wo))
        io = _cos(core, outer)
        bi = _cos(boundary, core)
        bo = _cos(boundary, outer)
        separation = None
        if None not in (io, bi, bo):
            # Give the two boundary comparisons together the same weight as
            # foreground vs. background. Do not require a midpoint embedding.
            separation = (2 * (1 - io) + (1 - bi) + (1 - bo)) / 8
        total = float(mass.sum())
        edge = float(np.clip(evidence.sum() / total, 0, 1)) if total > 1e-5 else None
        # Apply the same spatial detrending to the features and patch coverage.
        residual = _residual(p)
        centered_p = residual - np.sum(self.weights * residual)
        cov = np.einsum("hwc,hw->c", self.centered, self.weights * centered_p)
        denom = self.variance * np.sum(self.weights * centered_p**2)
        r2 = float(np.clip((cov @ cov) / denom, 0, 1)) if denom > 1e-12 else None
        # Pixels away from the boundary get no risk assignment (zero).
        risk = np.zeros_like(mass)
        np.divide(mass - evidence, mass, where=mass > 1e-5, out=risk)
        stats = dict(inner_patches=int(np.count_nonzero(wi)), outer_patches=int(np.count_nonzero(wo)),
                     boundary_patches=int(np.count_nonzero(wb)),
                     cos_inner_outer=io, cos_boundary_inner=bi, cos_boundary_outer=bo,
                     region_separation=separation, edge=edge, explained_variance=r2)
        # For unit-normalized tokens, mean squared distance from the weighted
        # centroid equals 1 - ||centroid||^2. Preserve missing support as null.
        for key, w in (("inner", wi), ("boundary", wb), ("outer", wo)):
            stats[key + "_variance"] = None
            if w.sum() > 0:
                mu = np.einsum("hwc,hw->c", self.features, w / w.sum())
                stats[key + "_variance"] = float(np.clip(1 - mu @ mu, 0, 1))
        # A sliver of a patch at the padded margin cannot supply a prototype.
        stats["score"] = None
        if None not in (edge, r2, separation) and wi.sum() >= 0.75 and wo.sum() >= 0.75:
            contrast = (1 - REGION_WEIGHT) * edge + REGION_WEIGHT * separation
            stats["score"] = (contrast * r2) ** 0.5
        return stats, np.clip(risk, 0, 1)

    def paint(self, target, risk):
        if target is not None:
            local = target[self.roi]
            np.maximum(local, risk[np.ix_(self.iy, self.ix)], out=local)


def local_boxes(region, *, small):
    """Up to two disjoint deterministic crops. Never consult competing masks."""
    h, w = region.shape
    step = 28 if small else 112
    if small:
        support = region
    else:
        # Count boundary pixels on a fixed lattice so candidates can reuse views.
        support = np.zeros_like(region, dtype=bool)
        support[1:] |= region[1:] != region[:-1]
        support[:, 1:] |= region[:, 1:] != region[:, :-1]
    tiles = np.add.reduceat(support, np.arange(0, h, step), axis=0)
    tiles = np.add.reduceat(tiles, np.arange(0, w, step), axis=1)
    boxes = []
    for index in np.argsort(-tiles.ravel(), kind="stable"):
        if not tiles.flat[index]:
            break
        i, j = np.unravel_index(index, tiles.shape)
        y = max(0, min(h - 2 * step, int(i) * step - step // 2))
        x = max(0, min(w - 2 * step, int(j) * step - step // 2))
        bottom, right = min(h, y + 2 * step), min(w, x + 2 * step)
        if any(y < b and bottom > t and x < r and right > l for t, l, b, r in boxes):
            continue
        boxes.append((y, x, bottom, right))
        if len(boxes) == 2:
            break
    return boxes
