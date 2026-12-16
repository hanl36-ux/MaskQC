"""Load candidates only. No training labels are read."""
import csv
from pathlib import Path
import numpy as np
import tifffile


def samples(root):
    root = Path(root)
    for folder in sorted(root.rglob("segmentations")):
        for raw in sorted((folder.parent / "image").glob("*.tif*")):
            masks = sorted(folder.glob(raw.stem + "_pred_*.tif*"))
            if masks:
                yield raw.stem, raw, masks
    for manifest in sorted(root.rglob("data.csv")):
        with manifest.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if "label_A" not in row:
                    break
                bases = [manifest.parent, *manifest.parent.glob("*lamella*")]
                base = next((p for p in bases if (p / row["image"]).is_file()), None)
                if base is None:
                    raise FileNotFoundError(row["image"])
                yield row["image_id"], base / row["image"], [
                    base / row["label_" + s] for s in "ABCD"]


def load(sample, depth=None):
    name, raw, paths = sample
    with tifffile.TiffFile(raw) as tif:
        shape = tif.series[0].shape
    key = None
    if depth is not None and len(shape) == 3:
        if depth < 2:
            raise ValueError("Use at least two slices")
        start = max(0, (shape[0] - depth) // 2)
        key = slice(start, start + depth)
    image = tifffile.imread(raw, key=key).astype(np.float32)
    if not np.isfinite(image).all():
        raise ValueError("Nonfinite raw image")
    image -= image.min()
    peak = image.max()
    if peak:
        image /= peak
    masks = []
    for path in paths:
        with tifffile.TiffFile(path) as t:
            if t.series[0].shape != shape:
                raise ValueError(f"Shape mismatch: {path}")
        mask = tifffile.imread(path, key=key)
        if mask.dtype.kind not in "biu" or mask.min() < 0 or mask.max() > 2147483647:
            raise ValueError(f"Invalid label values: {path}")
        masks.append(mask.astype(np.int32))
    ids = [p.parent.name if p.parent.name.endswith("_labels") else p.stem for p in paths]
    return image, masks, dict(sample_id=name, ndim=image.ndim, background=0,
        spacing=None, candidate_ids=ids, full_shape=shape, preview=image.shape != shape,
        mask_type="semantic" if name.startswith("img_") else "binary")


def demo(volume=False):
    y, x = np.indices((48, 48))
    image = (((x-24)**2 + (y-24)**2) < 121).astype(np.float32)
    if volume:
        image = np.stack([image]*4)
    masks = [np.roll(image.astype(np.int32), shift, axis=-1) for shift in (5, 0, 10)]
    return image, masks, dict(sample_id="demo", candidate_ids=["A","B","C"],
        ndim=image.ndim, mask_type="binary", spacing=None, background=0,
        full_shape=image.shape, preview=False)
