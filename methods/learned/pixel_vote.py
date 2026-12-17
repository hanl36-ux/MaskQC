"""Disagreement-pixel voting: rank candidates by their expected Dice under a learned pixel posterior.

Candidates of one image usually agree on almost every pixel; their order is decided only where
they disagree. Instead of regressing one score per candidate, a small U-Net sees the image and
the per-class vote fractions of the candidates and predicts the true class of every pixel. It is
trained with the reference mask on windows centred on disagreement, with the loss weighted on
disagreement pixels. Every disagreement pixel is a training sample, so a few dozen images give
millions of supervised decisions.

At inference the predicted posterior P replaces the votes at disagreement pixels (agreement
pixels keep their unanimous label) and each candidate gets the expected Macro Dice
  mean over IDs c > 0 of  2 * sum(P_c * [M == c]) / (sum(P_c) + sum([M == c])),
which is the quantity the challenge ranks by. Volumes are scored on evenly spaced slices with
foreground; intersections and sizes are summed over the slices.

Train with candidates that exclude the reference (manifest column "candidates" without the
reference mask), otherwise the vote already contains the answer.
Requires PyTorch (lazy import). Optional, experimental part of the learned method.
"""
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__:
    from . import dataset as ds
else:
    import dataset as ds

DEFAULTS = dict(manifest="", output="", crop=384, max_slices=16, val_fraction=0.2, seed=42,
                epochs=15, steps=200, batch=8, lr=1e-3, base=32, agree_weight=0.05,
                windows=8, tta=True, device="auto", amp=True)


def inputs(image, cands, classes):
    """Channels: image, vote fraction of each class 0..classes-1, disagreement flag."""
    stack = np.stack([np.asarray(c) for c in cands])
    votes = [(stack == c).mean(0) for c in range(classes)]
    disagree = (stack != stack[0]).any(0)
    return np.concatenate([np.asarray(image, np.float32)[None], np.stack(votes),
                           disagree[None]]).astype(np.float32), disagree


def build_unet(in_ch, classes, base=32):
    import torch
    from torch import nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                             nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = [base, base * 2, base * 4, base * 8]
            self.down = nn.ModuleList([block(in_ch, w[0]), block(w[0], w[1]), block(w[1], w[2]), block(w[2], w[3])])
            self.up = nn.ModuleList([nn.ConvTranspose2d(w[i + 1], w[i], 2, stride=2) for i in range(3)])
            self.dec = nn.ModuleList([block(w[i] * 2, w[i]) for i in range(3)])
            self.head = nn.Conv2d(w[0], classes, 1)

        def forward(self, x):
            skips = []
            for i, d in enumerate(self.down):
                x = d(x)
                if i < 3:
                    skips.append(x)
                    x = torch.nn.functional.max_pool2d(x, 2)
            for i in (2, 1, 0):
                x = self.up[i](x)
                x = self.dec[i](torch.cat([x, skips[i]], 1))
            return self.head(x)

    return UNet()


def _pad(a, size):
    """Pad the last two axes up to size (windows near small images)."""
    h, w = a.shape[-2:]
    if h >= size and w >= size:
        return a
    pad = [(0, 0)] * (a.ndim - 2) + [(0, max(0, size - h)), (0, max(0, size - w))]
    return np.pad(a, pad)


def train(config, log=print):
    """Train a voting model. Returns a summary with the checkpoint path."""
    import torch
    cfg = dict(DEFAULTS, **config)
    run = Path(cfg["output"]) / datetime.now().strftime("pixelvote_%Y%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    pairs = ds.read_manifest(cfg["manifest"])
    train_pairs, val_pairs = ds.split_pairs(pairs, cfg["val_fraction"], cfg["seed"])
    refs = [r for r in ds.load_references(train_pairs, 0, cfg["max_slices"], log, crop=cfg["crop"]) if "real" in r]
    vals = [r for r in ds.load_references(val_pairs, 0, cfg["max_slices"], log, crop=cfg["crop"]) if "real" in r]
    if not refs:
        raise ValueError("No references with candidates (manifest column 'candidates')")
    classes = int(max(max(int(r["mask"].max()), *(int(c.max()) for c in r["real"][0])) for r in refs + vals)) + 1
    device = "cuda" if cfg["device"] == "auto" and torch.cuda.is_available() else (
        "cpu" if cfg["device"] == "auto" else cfg["device"])
    model = build_unet(classes + 2, classes, cfg["base"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["epochs"] * cfg["steps"])
    amp = bool(cfg["amp"]) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    meta = dict(kind="pixel_vote", classes=classes, in_ch=classes + 2, config=cfg,
                created=datetime.now().isoformat(), n_train=len(refs), n_val=len(vals))
    log(f"{len(refs)} training planes, {len(vals)} validation planes, {classes} classes, device {device}")

    def sample():
        ref = refs[rng.integers(len(refs))]
        cands = ref["real"][0]
        k = int(rng.integers(2, len(cands) + 1))
        cands = [cands[i] for i in rng.permutation(len(cands))[:k]]
        y, x = ds.pick_windows(cands, cfg["crop"], 1, rng)[0]
        img = ds.cut(ref["image"], y, x, cfg["crop"])
        cs = [ds.cut(c, y, x, cfg["crop"]).astype(np.int32) for c in cands]
        target = ds.cut(ref["mask"], y, x, cfg["crop"]).astype(np.int64)
        turns, flip = int(rng.integers(4)), bool(rng.integers(2))
        aug = lambda a: np.ascontiguousarray(np.rot90(a, turns, axes=(-2, -1))[..., ::-1] if flip
                                             else np.rot90(a, turns, axes=(-2, -1)))
        x_in, dis = inputs(img, cs, classes)
        x_in, dis, target = aug(x_in), aug(dis), aug(target)
        w = np.where(dis, 1.0, cfg["agree_weight"]).astype(np.float32)
        return _pad(x_in, cfg["crop"]), _pad(target, cfg["crop"]), _pad(w, cfg["crop"])

    history, best = [], -np.inf
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, total = time.time(), 0.0
        for _ in range(cfg["steps"]):
            batch = [sample() for _ in range(cfg["batch"])]
            x = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
            y = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
            w = torch.from_numpy(np.stack([b[2] for b in batch])).to(device)
            with torch.autocast(device, enabled=amp):
                loss = torch.nn.functional.cross_entropy(model(x).float(), y, reduction="none")
                loss = (loss * w).sum() / w.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.detach())
        meta["epoch"] = epoch
        state = dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                     meta=json.loads(json.dumps(meta, default=float)))
        rho = _validate(model, vals, classes, cfg, device) if vals else float("nan")
        history.append(dict(epoch=epoch, train_loss=total / cfg["steps"], val_spearman=rho,
                            seconds=round(time.time() - t0, 1)))
        log(f"epoch {epoch}: loss {total / cfg['steps']:.4f}  val Spearman {rho:.3f}  {time.time() - t0:.0f} s")
        torch.save(state, run / "last.pt")
        if not vals or rho > best:
            best = rho
            torch.save(state, run / "best.pt")
        with open(run / "history.csv", "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_spearman,seconds\n")
            f.writelines(f"{h['epoch']},{h['train_loss']},{h['val_spearman']},{h['seconds']}\n" for h in history)
    (run / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return dict(run=str(run), best=str(run / "best.pt"), last=str(run / "last.pt"), history=history)


def _validate(model, vals, classes, cfg, device):
    from scipy.stats import spearmanr
    rhos = []
    for ref in vals:
        cands, true = ref["real"]
        if len(set(np.round(true, 9))) < 2:
            continue
        sums = _plane_sums(model, ref["image"], [np.asarray(c) for c in cands], classes, cfg, device)
        rho = spearmanr(_expected_dice(sums), true).correlation
        rhos.append(0.0 if np.isnan(rho) else rho)
    model.train()
    return float(np.mean(rhos)) if rhos else float("nan")


def _plane_sums(model, image, cands, classes, cfg, device):
    """Per candidate and class: (sum P_c*[M==c], sum P_c, sum [M==c]) on one 2D plane."""
    import torch
    model.eval()
    x_full, disagree = inputs(image, cands, classes)
    post = x_full[1:1 + classes].copy()                       # vote fractions
    if disagree.any():
        crop = cfg["crop"]
        acc = np.zeros_like(post)
        hits = np.zeros(post.shape[1:], np.float32)
        views = [(k, f) for k in range(4) for f in (False, True)] if cfg.get("tta", True) else [(0, False)]
        with torch.no_grad():
            for y, x in ds.pick_windows(cands, crop, cfg.get("windows", 8)):
                win = _pad(x_full[:, y:y + crop, x:x + crop], crop)
                batch = np.stack([np.ascontiguousarray(np.rot90(win, k, axes=(1, 2))[..., ::-1] if f
                                                       else np.rot90(win, k, axes=(1, 2))) for k, f in views])
                prob = torch.softmax(model(torch.from_numpy(batch).to(device)).float(), 1).cpu().numpy()
                back = [np.rot90(p[..., ::-1] if f else p, -k, axes=(1, 2)) for p, (k, f) in zip(prob, views)]
                p = np.mean(back, 0)
                h, w = min(crop, post.shape[1] - y), min(crop, post.shape[2] - x)
                acc[:, y:y + h, x:x + w] += p[:, :h, :w]
                hits[y:y + h, x:x + w] += 1
        use = disagree & (hits > 0)
        post[:, use] = acc[:, use] / hits[use]
    out = []
    for m in cands:
        m = np.asarray(m)
        out.append(np.array([[float((post[c] * (m == c)).sum()), float(post[c].sum()), float((m == c).sum())]
                             for c in range(classes)]))
    return np.stack(out)                                       # (k, classes, 3)


def _expected_dice(sums):
    scores = []
    for s in sums:
        vals = [2 * hit / (p + n) for c, (hit, p, n) in enumerate(s) if c > 0 and (p >= 0.5 or n > 0)]
        scores.append(float(np.mean(vals)) if vals else 1.0)
    return np.asarray(scores)


_CACHE = {}


def load(path):
    import torch
    path = Path(path)
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if key not in _CACHE:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        meta = ckpt["meta"]
        model = build_unet(meta["in_ch"], meta["classes"], meta["config"]["base"])
        model.load_state_dict(ckpt["state_dict"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _CACHE.clear()
        _CACHE[key] = (model.to(device).eval(), meta, device)
    return _CACHE[key]


def predict(image, masks, path):
    """Expected Macro Dice of each candidate (image YX or ZYX, masks same shape). Returns (scores, details)."""
    model, meta, device = load(path)
    cfg, classes = meta["config"], meta["classes"]
    masks = [np.asarray(m) for m in masks]
    if masks[0].max(initial=0) >= classes or any(m.max(initial=0) >= classes for m in masks):
        raise ValueError(f"Label IDs above {classes - 1} were not seen in training")
    if image.ndim == 2:
        planes = [None]
    else:
        union = np.zeros(image.shape[0], bool)
        for m in masks:
            union |= m.reshape(len(m), -1).any(1)
        planes = ds.pick_slices(union, cfg.get("max_slices", 16))
    total = 0
    for z in planes:
        img = ds.normalize(np.asarray(image if z is None else image[z], np.float32))
        total = total + _plane_sums(model, img, [m if z is None else m[z] for m in masks], classes, cfg, device)
    scores = _expected_dice(total)
    return scores, dict(weights=str(path), slices=[z for z in planes if z is not None], kind="pixel_vote",
                        note="Expected Macro Dice under the learned pixel posterior at disagreement pixels.")
