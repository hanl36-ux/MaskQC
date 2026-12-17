"""Pair external images with reference masks and synthesise scored candidates.

Only external training data belongs here. Never point this at official
competition files, key.csv or sample_groundtruth.

Everything in this file is NumPy/SciPy so that data checks run without PyTorch.
The same resizing, normalisation and channel encoding are used by train.py and
method.py, so training and inference see identical inputs.
"""
import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

if __package__:
    from .mask_io import FORMATS as MASK_FORMATS, read_array
    from .perturbation import check, dice, perturb
else:
    from mask_io import FORMATS as MASK_FORMATS, read_array
    from perturbation import check, dice, perturb

IMAGE_FORMATS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".npy", ".npz",
                 ".nii", ".nii.gz")
# Error types available to the candidate generator. The first five come from perturbation.py.
# cut (branch cut) only applies in within-object mode.
# warp, relabel and speck model the small errors seen between real candidates: boundaries that
# differ by 1-3 px, a region given the wrong class, and a tiny extra or missing class region.
ERRORS = ("dilate", "erode", "shift", "boundary", "drop", "spurious", "holes", "cut",
          "warp", "relabel", "speck")
FINE_OPS = ("warp", "relabel", "speck")
MASK_WORDS = ("mask", "masks", "label", "labels", "labelled", "seg", "segmentation",
              "gt", "groundtruth", "ground_truth", "annotation", "annotations",
              "reference", "ref", "cp_masks")
_MASK_SUFFIX = re.compile(r"[_\-. ]+(" + "|".join(MASK_WORDS) + r")$")


@dataclass(frozen=True)
class Pair:
    image: Path
    mask: Path
    group: str
    candidates: tuple = ()  # optional real candidate masks for this image (see read_manifest)


def strip_extension(name):
    lower = name.lower()
    for ext in (".ome.tiff", ".ome.tif", ".nii.gz"):
        if lower.endswith(ext):
            return name[:-len(ext)]
    return name.rsplit(".", 1)[0] if "." in name else name


def pairing_key(path):
    """Return (key, looks_like_mask). 'cell01_mask.tif' and 'cell01.png' share key 'cell01'."""
    stem = strip_extension(Path(path).name).lower()
    key, n = _MASK_SUFFIX.subn("", stem)
    while n:
        key, n = _MASK_SUFFIX.subn("", key)
    return key, key != stem


def _listing(folder, formats):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.name.lower().endswith(formats))


def pair_folders(image_dir, mask_dir):
    """Match files by name. Returns (pairs, problems) where problems lists readable messages.

    Mask names may carry a suffix such as _mask, _label, _seg or _gt. When both
    folders are the same, files with such a suffix are treated as masks.
    """
    image_dir, mask_dir = Path(image_dir), Path(mask_dir)
    for folder in (image_dir, mask_dir):
        if not folder.is_dir():
            raise ValueError(f"Folder not found: {folder}")
    same = image_dir.resolve() == mask_dir.resolve()
    images, masks, problems = {}, {}, []
    if same:
        for p in _listing(image_dir, IMAGE_FORMATS + MASK_FORMATS):
            key, is_mask = pairing_key(p)
            target = masks if is_mask else images
            if key in target:
                problems.append(f"Duplicate name {key}: {target[key].name} and {p.name}")
            target[key] = p
    else:
        for folder, formats, target in ((image_dir, IMAGE_FORMATS, images),
                                        (mask_dir, MASK_FORMATS, masks)):
            for p in _listing(folder, formats):
                key = pairing_key(p)[0]
                if key in target:
                    problems.append(f"Duplicate name {key}: {target[key].name} and {p.name}")
                target[key] = p
    pairs = [Pair(images[k], masks[k], k) for k in sorted(images.keys() & masks.keys())]
    problems += [f"No mask for image {images[k].name}" for k in sorted(images.keys() - masks.keys())]
    problems += [f"No image for mask {masks[k].name}" for k in sorted(masks.keys() - images.keys())]
    return pairs, problems


def read_manifest(path):
    """CSV with columns image, mask and optional group (source specimen). Relative paths
    are resolved against the CSV folder. Rows sharing a group always land in the same split.
    Optional column candidates: real candidate masks for the image, separated by ";". Their
    actual Macro Dice against mask becomes the training target (see real_fraction in train.py)."""
    path = Path(path)
    pairs = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"image", "mask"} <= set(reader.fieldnames):
            raise ValueError("Manifest needs the columns image and mask (group is optional)")
        for row in reader:
            image, mask = (path.parent / row["image"]), (path.parent / row["mask"])
            for p in (image, mask):
                if not p.is_file():
                    raise ValueError(f"Missing file in manifest: {p}")
            group = (row.get("group") or "").strip() or pairing_key(image)[0]
            cands = tuple(path.parent / c.strip() for c in (row.get("candidates") or "").split(";")
                          if c.strip())
            for p in cands:
                if not p.is_file():
                    raise ValueError(f"Missing candidate in manifest: {p}")
            pairs.append(Pair(image, mask, group, cands))
    if not pairs:
        raise ValueError("Manifest has no rows")
    return pairs


def split_pairs(pairs, val_fraction, seed):
    """Split by group so every slice and variant of a specimen stays on one side."""
    groups = sorted({p.group for p in pairs},
                    key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    n_val = int(round(len(groups) * val_fraction))
    if val_fraction > 0 and len(groups) >= 2:
        n_val = min(max(n_val, 1), len(groups) - 1)
    elif val_fraction > 0:
        raise ValueError("Validation needs at least two groups. Add data or set validation to 0.")
    val = set(groups[:n_val])
    return [p for p in pairs if p.group not in val], [p for p in pairs if p.group in val]


def read_image(path):
    """Grayscale float32 YX or ZYX. Colour channels are averaged."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".tif", ".tiff")):
        import tifffile
        a = tifffile.imread(path)
    elif name.endswith(".npy"):
        a = np.load(path, allow_pickle=False)
    elif name.endswith(".npz"):
        with np.load(path, allow_pickle=False) as f:
            if len(f.files) != 1:
                raise ValueError(f"{path.name}: NPZ images must hold exactly one array")
            a = f[f.files[0]]
    elif name.endswith((".nii", ".nii.gz")):
        import nibabel as nib
        a = np.asanyarray(nib.load(path).dataobj).T
    else:
        from PIL import Image
        with Image.open(path) as im:
            a = np.asarray(im)
    a = np.squeeze(a)
    if a.ndim == 3 and a.shape[-1] in (3, 4) and a.shape[0] > 4:
        a = a[..., :3].mean(-1)
    if a.ndim not in (2, 3):
        raise ValueError(f"{path.name}: expected a 2D or 3D grayscale image, got shape {a.shape}")
    a = a.astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError(f"{path.name}: image contains NaN or infinite values")
    return a


def read_reference(path):
    a = np.squeeze(read_array(path))
    if a.dtype == bool:
        a = a.astype(np.uint8)
    check(a)
    return a.astype(np.int32)


def normalize(image):
    """Robust per-slice scaling to [0,1] (1st to 99th percentile)."""
    image = np.asarray(image, np.float32)
    lo, hi = np.percentile(image, (1, 99))
    if hi <= lo:
        return np.zeros_like(image)
    return np.clip((image - lo) / (hi - lo), 0, 1).astype(np.float32)


def _target_shape(shape, size):
    factor = size / max(shape)
    return tuple(max(1, int(round(n * factor))) for n in shape)


def fit_image(image, size):
    """Resize the long side to size and pad bottom/right with zeros."""
    from PIL import Image
    th, tw = _target_shape(image.shape, size)
    method = Image.Resampling.BOX if th < image.shape[0] else Image.Resampling.BILINEAR
    small = np.asarray(Image.fromarray(np.asarray(image, np.float32), "F").resize((tw, th), method))
    out = np.zeros((size, size), np.float32)
    out[:th, :tw] = small
    return out


def fit_mask(mask, size):
    """Nearest-neighbour resize with the same geometry as fit_image."""
    th, tw = _target_shape(mask.shape, size)
    rows = np.minimum(((np.arange(th) + 0.5) * mask.shape[0] / th).astype(int), mask.shape[0] - 1)
    cols = np.minimum(((np.arange(tw) + 0.5) * mask.shape[1] / tw).astype(int), mask.shape[1] - 1)
    out = np.zeros((size, size), np.int32)
    out[:th, :tw] = np.asarray(mask)[np.ix_(rows, cols)]
    return out


def pick_slices(foreground_per_slice, limit):
    """Evenly spaced Z indices among slices with foreground (all slices if none)."""
    z = np.flatnonzero(foreground_per_slice)
    if not len(z):
        z = np.arange(len(foreground_per_slice))
    if limit and len(z) > limit:
        z = z[np.linspace(0, len(z) - 1, limit).round().astype(int)]
    return [int(i) for i in z]


def load_references(pairs, size, max_slices=16, log=print, slab_half=0, crop=0):
    """Return a list of dicts (image, mask, group, source) with 2D slices at training size.

    With crop > 0, slices stay at their original resolution (no resizing) so that windows of
    crop x crop pixels can be cut later; masks are stored as uint8 when the IDs allow it.

    With slab_half > 0, each 3D slice also stores a slab of 2*slab_half+1 neighbouring mask
    slices (resized in XY only) and the index of the centre slice. Errors are then applied
    to the slab in 3D, so Z shifts and slice-to-slice inconsistencies reach the centre slice.
    """
    if crop and slab_half:
        raise ValueError("Native-resolution crops and 3D slabs cannot be combined")
    fit_i = (lambda a: a.astype(np.float32)) if crop else (lambda a: fit_image(a, size))
    fit_m = _compact if crop else (lambda a: fit_mask(a, size))
    refs = []
    for pair in pairs:
        image, mask = read_image(pair.image), read_reference(pair.mask)
        if image.shape != mask.shape:
            raise ValueError(f"Shape mismatch: {pair.image.name} {image.shape} vs "
                             f"{pair.mask.name} {mask.shape}")
        if not mask.any():
            log(f"Skipped {pair.mask.name}: no foreground")
            continue
        planes = [None] if image.ndim == 2 else pick_slices(mask.reshape(len(mask), -1).any(1), max_slices)
        # 3D candidates are read slice by slice (only the planes used): ten 512^3 candidates
        # would need about 5 GiB in memory.
        real = [] if image.ndim == 3 else [read_reference(c) for c in pair.candidates]
        if any(c.shape != mask.shape for c in real) or any(
                _stack_shape(c) not in (None, mask.shape) for c in pair.candidates if image.ndim == 3):
            raise ValueError(f"Candidate shape differs from {pair.mask.name}")
        for z in planes:
            small = fit_m(mask if z is None else mask[z])
            if not small.any():
                continue
            ref = dict(image=normalize(fit_i(image if z is None else image[z])), mask=small,
                       group=pair.group, source=pair.mask.name if z is None else f"{pair.mask.name}[z={z}]")
            if z is not None and slab_half > 0:
                lo, hi = max(0, z - slab_half), min(len(mask), z + slab_half + 1)
                ref["slab"] = np.stack([fit_mask(mask[i], size) for i in range(lo, hi)])
                ref["center"] = z - lo
            if pair.candidates:
                # Target = Macro Dice at full resolution (of the slice for volumes), the same
                # quantity that the slice-averaged prediction approximates.
                full = mask if z is None else mask[z]
                cands = real if z is None else [_read_plane(c, z) for c in pair.candidates]
                ref["real"] = ([fit_m(c) for c in cands],
                               np.array([dice(full, c)[0] for c in cands], np.float32))
            refs.append(ref)
    return refs


def _stack_shape(path):
    """Shape of a TIFF stack without reading it (None for other formats)."""
    if Path(path).suffix.lower() not in (".tif", ".tiff"):
        return None
    import tifffile
    with tifffile.TiffFile(path) as tif:
        return tuple(tif.series[0].shape)


def _read_plane(path, z):
    """One Z plane of a label volume; TIFF stacks read only that page."""
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        import tifffile
        with tifffile.TiffFile(path) as tif:
            if len(tif.pages) > 1:
                a = tif.pages[z].asarray()
                check(a)
                return a.astype(np.int32)
    return read_reference(path)[z]


def _compact(mask):
    """Same label map in the smallest of uint8 / int32 (saves memory at full resolution)."""
    mask = np.asarray(mask)
    return mask.astype(np.uint8) if mask.max() < 256 else mask.astype(np.int32)


def cut(array, y, x, crop):
    """crop x crop window with top-left (y, x), zero-padded where it leaves the array."""
    out = np.zeros((crop, crop), array.dtype)
    part = array[y:y + crop, x:x + crop]
    out[:part.shape[0], :part.shape[1]] = part
    return out


def pick_windows(candidates, crop, count=1, rng=None):
    """Top-left corners of crop x crop windows where the candidates disagree.

    Weight = pixels where not all candidates carry the same label; with a single candidate or
    full agreement, the label boundaries instead. Without rng: the count windows with the most
    weight, greedily, without overlapping much (deterministic, used at inference). With rng:
    count windows sampled in proportion to their weight (training).
    """
    stack = np.stack([np.asarray(c) for c in candidates])
    weight = (stack != stack[0]).any(0) if len(stack) > 1 else np.zeros(stack.shape[1:], bool)
    if not weight.any():
        c = stack[0]
        weight = ndi.maximum_filter(c, 3) != ndi.minimum_filter(c, 3)
    h, w = weight.shape
    last = (max(0, h - crop), max(0, w - crop))
    if not weight.any():
        return [(last[0] // 2, last[1] // 2)] * (count if rng is not None else 1)
    f = max(1, crop // 16)                                    # work on a coarse grid
    hp, wp = -(-h // f) * f, -(-w // f) * f
    coarse = np.pad(weight, ((0, hp - h), (0, wp - w))).reshape(hp // f, f, wp // f, f).sum((1, 3))
    span = max(1, crop // f)
    density = ndi.uniform_filter(coarse.astype(np.float64), span, mode="constant")

    def corner(index):
        cy, cx = np.unravel_index(index, density.shape)
        return (int(np.clip(cy * f + f // 2 - crop // 2, 0, last[0])),
                int(np.clip(cx * f + f // 2 - crop // 2, 0, last[1])))

    if rng is not None:
        p = density.ravel() + 1e-12
        return [corner(i) for i in rng.choice(p.size, size=count, p=p / p.sum())]
    out = []
    for _ in range(count):
        index = int(np.argmax(density))
        if density.flat[index] <= 0 and out:
            break
        out.append(corner(index))
        cy, cx = np.unravel_index(index, density.shape)
        r = span * 3 // 4                                     # windows overlap by at most ~25%
        density[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] = 0
    return out


def _ball(shape, center, radius):
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum((g - c) ** 2 for g, c in zip(grid, center)) <= radius ** 2


def apply_error(mask, op, strength, rng, max_drop=3):
    """One whole-mask error on a 2D or 3D label map. strength is in pixels (a count for drop)."""
    seed = int(rng.integers(2 ** 32))
    if op in ("dilate", "erode", "shift", "boundary"):
        return perturb(mask, op, int(strength), seed)
    if op == "drop":
        return perturb(mask, "drop", int(rng.integers(1, max_drop + 1)), seed)
    if op in FINE_OPS:
        return fine_error(mask, op, rng)
    if op not in ("spurious", "holes"):
        raise ValueError(f"Unknown error type: {op}")
    labels = np.unique(mask)
    labels = labels[labels != 0]
    out = mask.copy()
    if not len(labels):  # an earlier error already removed everything
        return out
    for _ in range(int(rng.integers(1, 4))):
        if op == "spurious":
            # False-positive blob of an existing label placed in background.
            blob = _ball(mask.shape, rng.integers(0, mask.shape), max(1, int(strength)))
            out[blob & (out == 0)] = rng.choice(labels)
        else:
            # False-negative hole punched inside foreground.
            inside = np.argwhere(mask > 0)
            out[_ball(mask.shape, inside[rng.integers(len(inside))], max(1, int(strength)))] = 0
    return out


def fine_error(mask, op, rng):
    """Small errors whose size does not depend on strength (2D or 3D label map).

    warp:    smooth random displacement field of 1-3 px; labels near boundaries move locally.
    relabel: one connected region gets another label that already exists in the mask.
    speck:   1-3 tiny regions (radius 2-6 px) of any ID up to the largest one added anywhere, or
             one small connected region removed and filled with the surrounding label.
    """
    labels = np.unique(mask)
    labels = labels[labels != 0]
    out = mask.copy()
    if not len(labels):
        return out
    if op == "warp":
        amplitude = float(rng.uniform(1, 3))
        coords = np.indices(mask.shape, dtype=np.float32)
        for axis in range(mask.ndim):
            field = ndi.gaussian_filter(rng.standard_normal(mask.shape).astype(np.float32), 6)
            field /= max(float(np.abs(field).max()), 1e-6)
            coords[axis] += amplitude * field
        return ndi.map_coordinates(mask, coords, order=0, mode="nearest").astype(mask.dtype)
    if op == "relabel":
        if len(labels) < 2:
            return out
        source = rng.choice(labels)
        parts, n = ndi.label(mask == source)
        if not n:
            return out
        part = parts == int(rng.integers(1, n + 1))
        out[part] = rng.choice(labels[labels != source])
        return out
    if op != "speck":
        raise ValueError(f"Unknown error type: {op}")
    if rng.random() < 0.5:
        for _ in range(int(rng.integers(1, 4))):
            # Any ID up to the largest one, so a class absent from this mask (a gap in the IDs)
            # can appear, as when a candidate adds a small region of a class the reference lacks.
            out[_ball(mask.shape, rng.integers(0, mask.shape), int(rng.integers(2, 7)))] = \
                int(rng.integers(1, int(labels.max()) + 1))
        return out
    # Remove one small region (at most 1% of the foreground) of any label and give its pixels the
    # most common label around it (background included), like a missed small class region.
    limit = max(4, int(0.01 * (mask > 0).sum()))
    small = []
    for lab in labels:
        parts, n = ndi.label(mask == lab)
        sizes = np.bincount(parts.ravel())[1:]
        small += [(parts, i + 1) for i in np.flatnonzero(sizes <= limit)]
    if not small:
        return fine_error(mask, "speck", rng) if rng.random() < 0.5 else out
    parts, index = small[int(rng.integers(len(small)))]
    region = parts == index
    ring = ndi.binary_dilation(region, iterations=2) & ~region
    values, counts = np.unique(mask[ring], return_counts=True)
    out[region] = values[np.argmax(counts)] if len(values) else 0
    return out


MODES = ("global", "local", "within")
BASE_OPS = ("dilate", "erode", "shift", "boundary", "drop")


def _strength(rng, low, high):
    """Log-uniform integer in [low, high], so mild and severe errors both occur."""
    return max(low, min(high, int(round(np.exp(rng.uniform(np.log(low), np.log(high)))))))


def generate_candidate(source, items, mode, rng, ops=ERRORS, low=1, high=8, max_drop=3,
                       adaptive=False, peak=None):
    """One candidate from the perturbation tool's own operations, or None if infeasible.

    global: one or two whole-mask errors (adaptive: one operation scaled per component,
            as in random_masks.create).
    local:  local_errors.apply_local, different errors on different components (>= 2 edits).
    within: adaptive.within_object, disjoint edits on one connected component (>= 2 edits),
            including holes and branch cuts.
    With adaptive=True, low and high are percentages of the local object diameter.
    """
    if __package__:
        from .adaptive import scaled_steps, within_object
        from .local_errors import apply_local
    else:
        from adaptive import scaled_steps, within_object
        from local_errors import apply_local
    seed = int(rng.integers(2 ** 32))
    base = [op for op in ops if op in BASE_OPS]
    if mode == "local":
        if len(items) < 2 or len(base) < 2:
            return None
        out, records = apply_local(source, items, base, low, high, seed, adaptive)
        return out if len(records) >= 2 else None
    if mode == "within":
        enabled = [op for op in base if op != "drop"] + (["drop"] if "drop" in base else [])
        enabled += (["hole"] if "holes" in ops else []) + (["cut"] if "cut" in ops else [])
        if len(set(enabled)) < 2 or not items:
            return None
        out, records = within_object(source, items, enabled, low, high, seed, adaptive)
        return out if len(records) >= 2 else None
    pool = [op for op in ops if op != "cut"]
    if not pool:
        return None
    if adaptive:
        op = str(rng.choice(pool))
        if op == "drop":
            return perturb(source, "drop", int(rng.integers(1, max_drop + 1)), seed)
        if op in ("spurious", "holes"):
            return apply_error(source, op, scaled_steps(peak or 1, _strength(rng, low, high)), rng, max_drop)
        if op in FINE_OPS:
            return fine_error(source, op, rng)
        return apply_local(source, items, [op], low, high, seed, True, True)[0]
    out = source
    for op in rng.choice(pool, size=min(len(pool), 1 + int(rng.random() < 0.5)), replace=False):
        out = apply_error(out, str(op), _strength(rng, low, high), rng, max_drop)
    return out


def make_group(reference, rng, count=4, ops=ERRORS, low=1, high=8, max_drop=3, identity=0.2,
               modes=("global",), adaptive=False, balance=False, trials=6, slab=None, center=None):
    """count candidates derived from one reference slice, and their actual Macro Dice against it.

    Each slot picks a generation mode at random from modes. With balance=True the slots
    cycle through the target Dice bands of random_masks.BANDS in random order; each slot
    gets up to trials attempts and keeps the result closest to its band. With probability
    identity one slot holds the unchanged reference, so the model also sees perfect masks.
    When slab (Z x H x W) is given, errors are applied to the slab in 3D and the centre
    slice is kept, so Z errors reach the candidate.
    """
    if __package__:
        from .adaptive import depth_map
        from .local_errors import components
        from .random_masks import BANDS
    else:
        from adaptive import depth_map
        from local_errors import components
        from random_masks import BANDS
    if not ops or not modes:
        raise ValueError("Select at least one error type and one generation mode")
    source = reference if slab is None else slab
    need_items = adaptive or any(m != "global" for m in modes)
    items = components(source) if need_items else []
    peak = int(depth_map(source > 0).max()) if adaptive else None
    bands = [BANDS[i] for i in rng.permutation(len(BANDS))]
    candidates, scores = [], []
    if rng.random() < identity:
        candidates.append(reference.copy())
        scores.append(1.0)
    slot = 0
    while len(candidates) < count:
        band = bands[slot % len(bands)] if balance else None
        slot += 1
        best = None
        for _ in range(max(1, trials)):
            out = generate_candidate(source, items, str(rng.choice(list(modes))), rng, ops, low, high,
                                     max_drop, adaptive, peak)
            if out is None:
                continue
            cand = out if slab is None else out[center]
            if np.array_equal(cand, reference):
                continue
            score = dice(reference, cand)[0]
            miss = 0.0 if band is None or band[0] <= score < band[1] else min(abs(score - b) for b in band)
            if best is None or miss < best[0]:
                best = (miss, cand, score)
            if miss == 0:
                break
        if best is None:  # nothing feasible (e.g. tiny objects): fall back to a one-step dilation
            cand = perturb(reference, "dilate", 1, int(rng.integers(2 ** 32)))
            best = (0, cand, dice(reference, cand)[0])
        candidates.append(best[1])
        scores.append(best[2])
    order = rng.permutation(count)
    return [candidates[i] for i in order], np.array([scores[i] for i in order], np.float32)


def channels(use_consensus, class_channels=False):
    names = ["image", "foreground", "boundary"] + (["consensus"] if use_consensus else [])
    return names + (["label", "label_disagreement"] if class_channels else [])


def encode(image, candidates, use_consensus, class_channels=False):
    """Stack model inputs for every candidate: K x C x H x W float32.

    consensus is the leave-one-out mean foreground of the other candidates. It needs
    no reference, so it is equally available at inference.
    With class_channels, two class-aware channels follow (foreground alone hides which class
    a region has, so a wrong or extra class is invisible without them):
      label               label ID / largest ID in the group (0 = background)
      label_disagreement  share of the OTHER candidates whose label differs at that pixel;
                          an extra or missing class region lights up here
    """
    fg = np.stack([c > 0 for c in candidates]).astype(np.float32)
    edges = np.stack([ndi.maximum_filter(c, 3) != ndi.minimum_filter(c, 3) for c in candidates])
    stack = [np.broadcast_to(image, fg.shape), fg, edges.astype(np.float32)]
    k = len(candidates)
    if use_consensus:
        stack.append((fg.sum(0, keepdims=True) - fg) / (k - 1) if k > 1 else np.zeros_like(fg))
    if class_channels:
        labels = np.stack(candidates)
        peak = max(int(labels.max()), 1)
        stack.append(labels.astype(np.float32) / peak)
        if k > 1:
            same = np.stack([(labels == c).sum(0) - 1 for c in candidates])  # others agreeing
            stack.append(1 - same.astype(np.float32) / (k - 1))
        else:
            stack.append(np.zeros_like(fg))
    return np.stack(stack, axis=1).astype(np.float32)
