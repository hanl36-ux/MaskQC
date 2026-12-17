"""Learned quality model inference for the MaskQC pipeline.

Loads checkpoints written by train.py from MASKQC_LEARNED_WEIGHTS or, by default,
methods/learned/weights/model.pt, else the folder methods/learned/weights/.
MASKQC_LEARNED_WEIGHTS may list several checkpoints separated by os.pathsep (";" on Windows,
":" elsewhere); their logits are averaged (ensemble).

Model groups: a weights folder with one subfolder per group (for example weights/sem/*.pt and
weights/volume/*.pt), or groups separated by "|" in MASKQC_LEARNED_WEIGHTS. Each group is an
ensemble trained on one kind of data. For every input the first group (in name order) whose
training-domain profile accepts it is used; details["group"] names it.
Modes (MASKQC_LEARNED_MODE, used when MASKQC_LEARNED_WEIGHTS is not set): "machine" (default) loads
methods/learned/weights/, models trained to rank machine-made candidates only; "with_proofread" loads
methods/learned/weights/with_proofread/, models for candidate sets that also contain a human-proofread mask.
Test-time augmentation (8 flips/rotations) is on by default; MASKQC_LEARNED_TTA=0 turns it off.
Without PyTorch or weights the method reports available=False with a reason.
Scores are predicted Macro Dice; for volumes they are averaged over evenly spaced slices
that contain foreground.

Domain check: when the checkpoint carries a training profile (domain.py) and the input is
outside it (other dimensionality, label count or object scale), a learned score has no
support. MASKQC_LEARNED_DOMAIN then decides: "consensus" (default) returns the
reference-free consensus score (mean pairwise Dice) and says so in details["fallback"];
"unavailable" returns available=False; "off" ignores the check.
"""
import os
from pathlib import Path

DEFAULT_DIR = Path(__file__).with_name("weights")
DEFAULT_WEIGHTS = DEFAULT_DIR / "model.pt"
GROUP_SEP = "|"
MODES = {"machine": DEFAULT_DIR, "with_proofread": DEFAULT_DIR / "with_proofread"}
_CACHE = {}


def _unavailable(reason):
    return dict(method="learned", available=False, scores=None, heatmaps=None,
                details={"reason": reason})


def weights_path():
    env = os.environ.get("MASKQC_LEARNED_WEIGHTS")
    if env:
        return env if GROUP_SEP in env else Path(env)
    mode = (os.environ.get("MASKQC_LEARNED_MODE") or "machine").strip().lower()
    if mode not in MODES:
        raise ValueError(f"Unknown MASKQC_LEARNED_MODE {mode!r}: use " + " or ".join(MODES))
    base = Path(MODES[mode])
    if mode == "machine" and ((base / "model.pt").is_file() or not base.is_dir()):
        return base / "model.pt"  # single-checkpoint install (or nothing installed: names the expected file)
    return base


def split_weights(path):
    """One or more checkpoint paths from a path, a list, or a string joined with os.pathsep."""
    if isinstance(path, (list, tuple)):
        return [Path(p) for p in path]
    return [Path(p) for p in str(path).split(os.pathsep) if p.strip()]


def weight_groups(path):
    """[(name, [checkpoints])] from a list of lists, a folder (checkpoints directly inside form the
    group "default", each subfolder with checkpoints is a group named after it), a string with
    groups separated by "|", or a single checkpoint / ensemble (one group "default")."""
    if isinstance(path, (list, tuple)) and path and all(isinstance(g, (list, tuple)) for g in path):
        return [(f"group{i + 1}", [Path(p) for p in g]) for i, g in enumerate(path)]
    if isinstance(path, (str, Path)) and GROUP_SEP in str(path):
        return [(f"group{i + 1}", split_weights(g)) for i, g in enumerate(str(path).split(GROUP_SEP)) if g.strip()]
    if isinstance(path, (str, Path)) and Path(path).is_dir():
        root = Path(path)
        top = sorted(root.glob("*.pt"))
        subs = [(d.name, sorted(d.glob("*.pt"))) for d in sorted(root.iterdir()) if d.is_dir()]
        return ([("default", top)] if top else []) + [g for g in subs if g[1]]
    return [("default", split_weights(path))]


def all_weights(path):
    return [p for _, paths in weight_groups(path) for p in paths]


def load(path):
    import torch
    if __package__:
        from .train import build_model
    else:
        from train import build_model
    path = Path(path)
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key not in _CACHE:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        meta = ckpt["meta"]
        model, _ = build_model(len(meta["channels"]), pretrained=False,
                               backbone=meta["config"].get("backbone", "resnet18"))
        model.load_state_dict(ckpt["state_dict"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if len(_CACHE) >= 8:
            _CACHE.clear()
        _CACHE[key] = (model.to(device).eval(), meta, device)
    return _CACHE[key]


def predict(image, masks, path, tta=None, domain_mode=None):
    """Score candidates with the checkpoint(s) at path. Returns (scores, details).

    image: YX or ZYX float array; masks: list of same-shape integer label maps.
    path: one checkpoint, a list, or several joined with os.pathsep (logits are averaged).
    tta: average over the 8 flips/rotations of every input. None = the checkpoint setting
    (config key tta), overridden by the environment variable MASKQC_LEARNED_TTA (1 or 0).
    domain_mode: "consensus", "unavailable" or "off"; None = MASKQC_LEARNED_DOMAIN or
    "consensus". With "unavailable" an out-of-domain input raises OutOfDomain.
    """
    import numpy as np
    if __package__:
        from . import domain
        from .evaluate import consensus_scores
    else:
        import domain
        from evaluate import consensus_scores

    if len(masks) < 1 or any(m.shape != image.shape for m in masks):
        raise ValueError("Need at least one mask with the same shape as the image")
    groups = [(name, paths) for name, paths in weight_groups(path) if paths]
    if not groups:
        raise ValueError("No checkpoint given")
    mode = (domain_mode or os.environ.get("MASKQC_LEARNED_DOMAIN") or "consensus").strip().lower()
    if mode not in ("consensus", "unavailable", "off"):
        raise ValueError(f"Unknown domain mode {mode!r}: use consensus, unavailable or off")
    checked, chosen = [], None
    for name, group_paths in groups:
        _, meta, _ = load(group_paths[0])
        profile = domain.read_profile(group_paths[0], meta)
        inside, reasons, found = (True, [], {}) if mode == "off" else \
            domain.check(profile, masks, meta["config"].get("max_slices", 16))
        checked.append(dict(group=name, profile=profile is not None, inside=inside, reasons=reasons))
        if inside:
            chosen = (name, group_paths, profile, found)
            break
    many = len(groups) > 1
    if chosen:
        name, paths, profile, found = chosen
        domain_info = dict(profile=profile is not None, inside=True, reasons=[], features=found, mode=mode)
    else:
        paths = groups[0][1]
        reasons = [f"{c['group']}: {r}" if many else r for c in checked for r in c["reasons"]]
        domain_info = dict(profile=any(c["profile"] for c in checked), inside=False, reasons=reasons,
                           features=found, mode=mode)
    domain_info.update(group=chosen[0] if chosen else None, groups=checked)
    inside = chosen is not None
    if not inside:
        if mode == "unavailable":
            raise OutOfDomain("; ".join(reasons))
        scores = np.asarray(consensus_scores(masks), float)
        return scores, dict(weights=os.pathsep.join(map(str, all_weights(path))), slices=[], fallback="consensus",
                            domain=domain_info, group=None, logits=None,
                            note="Input outside the training domain of the checkpoint; scores are the "
                                 "reference-free consensus (mean pairwise Dice), not a learned prediction.")
    runs = [_predict_one(image, masks, p, tta) for p in paths]
    logits = np.mean([r[0] for r in runs], axis=0)
    details = runs[0][1]
    # Average logits over models, then apply the sigmoid in float64 (see _predict_one).
    scores = np.clip(1 / (1 + np.exp(-logits)), 0, 1)
    details["confidence"] = confidence(logits, paths[0].parent / "confidence.json")
    details.update(weights=os.pathsep.join(map(str, paths)), ensemble=len(paths), group=chosen[0],
                   logits=[float(v) for v in logits], fallback=None, domain=domain_info)
    return scores, details


def confidence(logits, path):
    """Ranking confidence from the gap between the two highest logits, with thresholds fixed on held-out
    data and stored next to the model group (confidence.json: {"low": x, "high": y, "source": "..."}).
    It says how clearly the first candidate beats the second, not whether either is good: a low level
    means the top candidates are close to each other."""
    import json
    import numpy as np
    order = np.sort(np.asarray(logits, float))
    margin = float(order[-1] - order[-2]) if len(order) > 1 else None
    out = dict(margin=margin, level=None, meaning="How clearly the first candidate beats the second. "
               "Not a quality estimate: near-equal candidates can be equally good or equally bad.")
    if margin is None:
        out["level"] = "single candidate"
    elif not Path(path).is_file():
        out["level"] = "uncalibrated"
    else:
        cal = json.loads(Path(path).read_text(encoding="utf-8"))
        out.update(level="high" if margin >= cal["high"] else "medium" if margin >= cal["low"] else "low",
                   thresholds=dict(low=cal["low"], high=cal["high"]), source=cal.get("source"),
                   held_out=cal.get("held_out"))
    return out


class OutOfDomain(ValueError):
    """The input is outside the training domain of the checkpoint."""


def _predict_one(image, masks, path, tta=None):
    """Logits and details of one checkpoint."""
    import numpy as np
    import torch
    if __package__:
        from . import dataset as ds
    else:
        import dataset as ds

    model, meta, device = load(path)
    cfg = meta["config"]
    size, consensus = cfg["size"], cfg["consensus"]
    if image.ndim == 2:
        planes = [None]
    else:
        union = np.zeros(image.shape[0], bool)
        for m in masks:
            union |= np.asarray(m).reshape(len(m), -1).any(1)
        planes = ds.pick_slices(union, cfg.get("max_slices", 16))
    crop, classes = cfg.get("crop", 0), cfg.get("class_channels", False)
    if tta is None:
        env = os.environ.get("MASKQC_LEARNED_TTA")
        # On by default: the inference rule chosen on held-out data (8 flips/rotations per window).
        tta = True if env is None else env.strip() not in ("", "0", "false", "False")
    views = [(k, f) for k in range(4) for f in (False, True)] if tta else [(0, False)]

    def score(img, cands):
        """Logits of all candidates for one 2D input, averaged over the selected views."""
        batch = np.concatenate([ds.encode(_view(img, k, f), [_view(c, k, f) for c in cands], consensus, classes)
                                for k, f in views])
        out = model(torch.from_numpy(batch).to(device)).squeeze(1).double().cpu().numpy()
        return out.reshape(len(views), len(cands)).mean(0)

    per_slice, windows = [], []
    with torch.no_grad():
        for z in planes:
            img = image if z is None else image[z]
            if crop:
                # Native resolution: score the windows where the candidates disagree most and
                # average their logits (same windows for every candidate).
                full = ds.normalize(np.asarray(img, np.float32))
                cands = [np.asarray(m if z is None else m[z]) for m in masks]
                corners = ds.pick_windows(cands, crop, cfg.get("crops", 4))
                windows.append(corners)
                per_slice.append(np.mean([score(ds.cut(full, y, x0, crop),
                                                [ds.cut(c, y, x0, crop).astype(np.int32) for c in cands])
                                          for y, x0 in corners], axis=0))
                continue
            cands = [ds.fit_mask(m if z is None else m[z], size) for m in masks]
            per_slice.append(score(ds.normalize(ds.fit_image(img, size)), cands))
    # Average logits over slices; the caller applies the sigmoid in float64: near-perfect
    # candidates saturate to exactly 1.0 in float32 and would lose their order.
    logits = np.mean(per_slice, axis=0)
    details = dict(weights=str(path), slices=[z for z in planes if z is not None],
                   input_size=size, channels=meta["channels"], device=device,
                   trained_epoch=meta.get("epoch"), logits=[float(v) for v in logits],
                   crop=crop, windows=windows, tta=bool(tta),
                   note="Predicted Macro Dice on resized slices, averaged over slices. "
                        "Uncalibrated across datasets; compare within one image.")
    return logits, details



def _view(array, turns, flip):
    """One of the 8 flips/rotations of a square 2D array (test-time augmentation)."""
    import numpy as np
    array = np.rot90(array, turns)
    return np.ascontiguousarray(array[:, ::-1] if flip else array)


def evaluate(image, masks, metadata):
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError:
        return _unavailable("PyTorch and torchvision are not installed. See methods/learned/README.md.")
    try:
        source = weights_path()
    except ValueError as e:
        return _unavailable(str(e))
    paths = all_weights(source)
    missing = [p for p in paths if not p.is_file()]
    if missing or not paths:
        return _unavailable(f"No trained weights at {missing[0] if missing else source}. Train with "
                            "methods/learned/train_gui.py and install the checkpoint, or set MASKQC_LEARNED_WEIGHTS.")
    try:
        scores, details = predict(image, masks, source)
    except OutOfDomain as e:
        return _unavailable(f"Input outside the training domain of the learned model: {e}")
    details["mode"] = (os.environ.get("MASKQC_LEARNED_MODE") or "machine").strip().lower() \
        if not os.environ.get("MASKQC_LEARNED_WEIGHTS") else "custom weights"
    return dict(method="learned", available=True, scores=scores.tolist(),
                heatmaps=[None] * len(masks), details=details)
