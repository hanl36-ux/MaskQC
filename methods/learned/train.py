"""Train the Learned quality model on external images with trusted reference masks.

Each step draws reference slices, synthesises a group of candidates per slice with
dataset.make_group, and trains a ResNet18 regressor on (image, candidate) inputs.
The target is the actual Macro Dice against the reference. A pairwise ranking loss
inside each group matches the task: ranking candidates for the same image.

Usage (GUI): python -m methods.learned.train_gui
Usage (CLI): python -m methods.learned.train --images DIR --masks DIR --output DIR
             python -m methods.learned.train --config previous_run/config.json
"""
import argparse
import csv
import json
import math
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__:
    from . import dataset as ds
    from . import domain
else:
    import dataset as ds
    import domain

DEFAULTS = dict(
    image_dir="", mask_dir="", manifest="", output="",
    size=256, max_slices=16, val_fraction=0.2, seed=42,
    epochs=30, repeats=4, groups_per_batch=8, candidates=4,
    lr=3e-4, weight_decay=1e-4, rank_weight=1.0, rank_margin=0.01, top1_weight=0.0, top1_temperature=0.005,
    shared_fraction=0.0, shared_ops=("erode", "drop_class", "swap_class", "spurious_class"), shared_max=8, patience=8,
    ops=list(ds.ERRORS), low=1, high=8, max_drop=3, identity=0.2,
    modes=list(ds.MODES), adaptive=False, balance=True, trials=6, slab_half=0,
    real_fraction=0.0, mix_fraction=0.0, crop=0, crops=4, tta=False, consensus=True, class_channels=False,
    pretrained=True, device="auto", workers=0, amp=True, backbone="resnet18",
)
WEIGHTS = Path(__file__).with_name("weights") / "model.pt"


BACKBONES = ("resnet18", "resnet34", "resnet50")


def build_model(n_channels, pretrained=False, log=print, backbone="resnet18"):
    """ResNet (18, 34 or 50) with an n-channel stem and one output logit (predicted quality)."""
    import torch
    from torch import nn
    import torchvision.models as tvm

    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}: use one of {', '.join(BACKBONES)}")
    factory = getattr(tvm, backbone)
    weights = {"resnet18": tvm.ResNet18_Weights, "resnet34": tvm.ResNet34_Weights,
               "resnet50": tvm.ResNet50_Weights}[backbone].DEFAULT
    net, used = None, False
    if pretrained:
        try:
            net, used = factory(weights=weights), True
        except Exception as exc:  # offline or blocked download
            log(f"ImageNet weights unavailable ({type(exc).__name__}: {exc}). Using random init.")
    if net is None:
        net = factory(weights=None)
    old = net.conv1
    net.conv1 = nn.Conv2d(n_channels, 64, 7, 2, 3, bias=False)
    if used:
        with torch.no_grad():
            net.conv1.weight.copy_(old.weight.mean(1, keepdim=True).repeat(1, n_channels, 1, 1)
                                   * 3 / n_channels)
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net, used


class GroupSet:
    """torch-style dataset: item i -> (K x C x H x W inputs, K actual Dice scores)."""

    def __init__(self, refs, cfg, train):
        self.refs, self.cfg, self.train = refs, dict(DEFAULTS, **cfg), train
        self.epoch = 0

    def __len__(self):
        return len(self.refs) * (self.cfg["repeats"] if self.train else 1)

    def __getitem__(self, i):
        cfg = self.cfg
        ref = self.refs[i % len(self.refs)]
        # Validation candidates are fixed across epochs; training candidates change every epoch.
        key = (cfg["seed"], self.epoch, i) if self.train else (cfg["seed"], 10 ** 9 + i)
        rng = np.random.default_rng(key)
        real = ref.get("real")
        n_real = len(real[0]) if real is not None else 0
        if self.train and cfg["crop"] and n_real >= 1 and cfg["shared_fraction"] and \
                rng.random() < cfg["shared_fraction"]:
            return self.shared_group(ref, real, rng)
        if n_real >= 2 and cfg["real_fraction"] > 0 and (not self.train or rng.random() < cfg["real_fraction"]):
            if n_real >= cfg["candidates"]:
                if self.train and cfg["crop"] and cfg["mix_fraction"] and rng.random() < cfg["mix_fraction"]:
                    return self.mixed_group(ref, real, rng)
                return self.real_group(ref, real, rng)
            if self.train and cfg["crop"]:
                # Fewer real candidates than the group size: fill the group by recombining them.
                return self.mixed_group(ref, real, rng)
        image, reference = ref["image"], ref["mask"]
        if cfg["crop"]:
            # Native-resolution window around label boundaries; the target is the Dice of the window.
            y, x = ds.pick_windows([reference], cfg["crop"], 1, rng)[0]
            image = ds.cut(image, y, x, cfg["crop"])
            reference = ds.cut(reference, y, x, cfg["crop"]).astype(np.int32)
        cands, scores = ds.make_group(
            reference, rng, cfg["candidates"], cfg["ops"], cfg["low"], cfg["high"], cfg["max_drop"],
            cfg["identity"] if self.train else 0.25, modes=cfg["modes"], adaptive=cfg["adaptive"],
            balance=cfg["balance"], trials=cfg["trials"], slab=ref.get("slab"), center=ref.get("center"))
        return ds.encode(image, cands, cfg["consensus"], cfg["class_channels"]), scores

    def mixed_group(self, ref, real, rng):
        """Group of new candidates recombined from real ones (training only).

        Inside a window where the real candidates disagree, a candidate takes the labels of
        another real candidate in a random subset of their disagreement regions. Every error
        still comes from a real segmentation, but the combinations are new, so the model sees
        many more realistic near-ties. The target is the exact whole-image Macro Dice, updated
        from cached full-image label counts by the changes inside the window."""
        from scipy import ndimage
        cfg, (masks, _) = self.cfg, real
        crop = cfg["crop"]
        y, x = ds.pick_windows(masks, crop, 1, rng)[0]
        ref_w = ds.cut(ref["mask"], y, x, crop).astype(np.int32)
        cands_w = [ds.cut(m, y, x, crop).astype(np.int32) for m in masks]
        if "_full_counts" not in ref:
            ref["_full_counts"] = [_label_counts(ref["mask"], m) for m in masks]
        full = ref["_full_counts"]
        out, scores = [], []
        for _ in range(cfg["candidates"]):
            i = int(rng.integers(len(masks)))
            cand, counts = cands_w[i], full[i]
            others = [d for d in range(len(masks)) if d != i]
            if others and rng.random() > 0.3:
                d = others[int(rng.integers(len(others)))]
                regions, n = ndimage.label(cands_w[i] != cands_w[d])
                if n:
                    take = rng.random(n + 1) < rng.uniform(0.2, 0.8)
                    take[0] = False
                    sel = take[regions]
                    cand = cands_w[i].copy()
                    cand[sel] = cands_w[d][sel]
                    counts = _add_counts(full[i], _label_counts(ref_w, cands_w[i]), -1)
                    counts = _add_counts(counts, _label_counts(ref_w, cand), 1)
            out.append(cand)
            scores.append(_dice_from_counts(counts))
        image = ds.cut(ref["image"], y, x, crop)
        turns, flip = int(rng.integers(4)), bool(rng.integers(2))

        def aug(a):
            a = np.rot90(a, turns)
            return np.ascontiguousarray(a[:, ::-1] if flip else a)
        return (ds.encode(aug(image), [aug(c) for c in out], cfg["consensus"], cfg["class_channels"]),
                np.asarray(scores, np.float32))

    def shared_group(self, ref, real, rng):
        """Group whose candidates all carry the SAME error (training only, for absolute quality).

        Real candidates are cut to one window and one shared operation with the same parameters is
        applied to each of them, so they keep agreeing with each other while their quality drops,
        which is what the consensus cannot see. A quarter of the groups get no operation. The
        target is the Macro Dice of the window, i.e. the quality the model actually sees."""
        cfg, (masks, _) = self.cfg, real
        crop = cfg["crop"]
        y, x = ds.pick_windows(masks, crop, 1, rng)[0]
        ref_w = ds.cut(ref["mask"], y, x, crop).astype(np.int32)
        pick = rng.integers(len(masks), size=cfg["candidates"])
        cands = [ds.cut(masks[i], y, x, crop).astype(np.int32) for i in pick]
        if rng.random() >= 0.25:
            op = cfg["shared_ops"][int(rng.integers(len(cfg["shared_ops"])))]
            cands = shared_error(cands, op, rng, cfg["shared_max"])
        scores = np.array([ds.dice(ref_w, c)[0] for c in cands], np.float32)
        image = ds.cut(ref["image"], y, x, crop)
        turns, flip = int(rng.integers(4)), bool(rng.integers(2))

        def aug(a):
            a = np.rot90(a, turns)
            return np.ascontiguousarray(a[:, ::-1] if flip else a)
        return ds.encode(aug(image), [aug(c) for c in cands], cfg["consensus"], cfg["class_channels"]), scores

    def real_group(self, ref, real, rng):
        """Group of real candidates with their actual Dice. Training draws a random subset and
        order plus a random flip/rotation (applied to image and masks alike)."""
        cfg, (masks, scores) = self.cfg, real
        pick = rng.permutation(len(masks))[:cfg["candidates"]] if self.train else np.arange(cfg["candidates"])
        image, cands = ref["image"], [masks[i] for i in pick]
        if cfg["crop"]:
            # Window where the candidates disagree; the target stays the whole-image Dice.
            y, x = ds.pick_windows(cands, cfg["crop"], 1, rng)[0]
            image = ds.cut(image, y, x, cfg["crop"])
            cands = [ds.cut(c, y, x, cfg["crop"]).astype(np.int32) for c in cands]
        if self.train:
            turns, flip = int(rng.integers(4)), bool(rng.integers(2))
            def aug(a):
                a = np.rot90(a, turns)
                return np.ascontiguousarray(a[:, ::-1] if flip else a)
            image, cands = aug(image), [aug(c) for c in cands]
        return (ds.encode(image, cands, cfg["consensus"], cfg["class_channels"]),
                scores[pick].astype(np.float32))


def shared_error(cands, op, rng, strength=8):
    """Apply one error with the same parameters to every candidate (see GroupSet.shared_group).
    erode: shrink every label by k px; dilate: grow labels into background by k px;
    drop_class: remove one label present in the window; swap_class: relabel one label as another
    in a random rectangle; spurious_class: paint a random blob with a label; shift: move all
    labels by k px; holes: punch background holes into labels."""
    from scipy import ndimage
    present = sorted({int(v) for c in cands for v in np.unique(c) if v})
    h, w = cands[0].shape
    k = int(rng.integers(1, strength + 1))
    if not present:
        return cands
    if op == "erode":
        def f(m):
            out = m.copy()
            for c in present:
                out[(m == c) & ~ndimage.binary_erosion(m == c, iterations=k)] = 0
            return out
    elif op == "dilate":
        def f(m):
            return np.where(m == 0, ndimage.grey_dilation(m, size=2 * k + 1), m)
    elif op == "drop_class":
        c = present[int(rng.integers(len(present)))]
        def f(m):
            return np.where(m == c, 0, m)
    elif op in ("swap_class", "spurious_class", "holes"):
        y0, x0 = int(rng.integers(h)), int(rng.integers(w))
        y1, x1 = min(h, y0 + int(rng.integers(h // 8, h // 2 + 1))), min(w, x0 + int(rng.integers(w // 8, w // 2 + 1)))
        box = np.zeros((h, w), bool)
        box[y0:y1, x0:x1] = True
        if op == "swap_class":
            a = present[int(rng.integers(len(present)))]
            b = int(rng.choice([v for v in range(int(max(present)) + 1) if v != a]))
            def f(m):
                return np.where(box & (m == a), b, m)
        elif op == "spurious_class":
            c = present[int(rng.integers(len(present)))]
            blob = ndimage.gaussian_filter(rng.random((h, w)), 8) > 0.5
            def f(m):
                return np.where(box & blob, c, m)
        else:
            holes = ndimage.gaussian_filter(rng.random((h, w)), 4) > 0.53
            def f(m):
                return np.where(box & holes & (m > 0), 0, m)
    elif op == "shift":
        dy, dx = int(rng.integers(-k, k + 1)), int(rng.integers(-k, k + 1))
        def f(m):
            return np.roll(m, (dy, dx), (0, 1))
    else:
        raise ValueError(f"Unknown shared operation {op!r}")
    return [f(c).astype(np.int32) for c in cands]


def _label_counts(reference, candidate):
    """Rows: reference size, candidate size and overlap per label ID (index = ID)."""
    r, c = np.asarray(reference).ravel(), np.asarray(candidate).ravel()
    m = int(max(r.max(initial=0), c.max(initial=0))) + 1
    return np.stack([np.bincount(r, minlength=m), np.bincount(c, minlength=m),
                     np.bincount(r[r == c], minlength=m)]).astype(np.int64)


def _add_counts(a, b, sign):
    m = max(a.shape[1], b.shape[1])
    pad = lambda x: np.pad(x, ((0, 0), (0, m - x.shape[1])))
    return pad(a) + sign * pad(b)


def _dice_from_counts(counts):
    """Macro Dice over nonzero IDs present in either mask (same rule as perturbation.dice)."""
    a, b, hit = counts
    valid = (a + b) > 0
    valid[0] = False
    return float(np.mean(2 * hit[valid] / (a[valid] + b[valid]))) if valid.any() else 1.0


def top1_loss(logits, targets, temperature=0.005):
    """Listwise "top one" loss (ListNet): cross entropy between softmax(targets / temperature)
    and softmax(logits) within each image. A small temperature puts the target mass on the
    best candidate, so the loss stresses which candidate is first rather than every pair."""
    import torch.nn.functional as F
    target = F.softmax(targets / temperature, dim=1)
    return -(target * F.log_softmax(logits, dim=1)).sum(1).mean()


def ranking_loss(logits, targets, margin=0.01):
    """Pairwise logistic loss over candidate pairs of the same image (RankNet style).

    Pairs whose true Dice differs by at most margin are ignored. Real candidates often differ
    by about 0.01 or less, so use a small margin (e.g. 0) when such pairs matter.
    """
    import torch.nn.functional as F
    diff_t = targets[:, :, None] - targets[:, None, :]
    diff_l = logits[:, :, None] - logits[:, None, :]
    pairs = diff_t > margin
    if not pairs.any():
        return logits.sum() * 0
    return F.softplus(-diff_l[pairs]).mean()


def group_metrics(pred, true):
    """MAE, mean within-group Spearman and top-1 accuracy (best predicted = best actual)."""
    from scipy.stats import spearmanr
    rhos, top1 = [], []
    for p, t in zip(pred, true):
        if np.ptp(t) > 1e-6:
            if np.ptp(p) > 0:
                rhos.append(spearmanr(p, t).statistic)
            else:
                rhos.append(0.0)
            top1.append(float(t[np.argmax(p)] >= t.max() - 1e-6))
    return dict(mae=float(np.abs(pred - true).mean()),
                spearman=float(np.mean(rhos)) if rhos else float("nan"),
                top1=float(np.mean(top1)) if top1 else float("nan"))


def collect_pairs(cfg):
    if cfg.get("manifest"):
        return ds.read_manifest(cfg["manifest"]), []
    if not (cfg.get("image_dir") and cfg.get("mask_dir")):
        raise ValueError("Choose an image folder and a mask folder, or a manifest CSV")
    return ds.pair_folders(cfg["image_dir"], cfg["mask_dir"])


def resolve_device(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available in this PyTorch build")
    return name


def train(config, log=print, on_epoch=None, on_step=None, stop=None):
    """Run one training job. Returns a summary dict. Writes into a new folder under output.

    log(str), on_epoch(dict), on_step(done, total) are optional callbacks; stop is an
    optional threading.Event that ends training after the current batch.
    """
    import torch
    from torch.utils.data import DataLoader

    cfg = dict(DEFAULTS, **config)
    if not cfg["output"]:
        raise ValueError("Choose an output folder")
    if not cfg["ops"] or not cfg["modes"]:
        raise ValueError("Select at least one error type and one generation mode")
    if cfg["adaptive"] and cfg["high"] > 50:
        raise ValueError("Adaptive strength is a percentage: use 1 to 50")
    if not (1 <= cfg["low"] <= cfg["high"]) or cfg["candidates"] < 2:
        raise ValueError("Need 1 <= min strength <= max strength and at least two candidates")
    run = Path(cfg["output"]) / datetime.now().strftime("learned_%Y%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"] % 2 ** 32)

    pairs, problems = collect_pairs(cfg)
    for msg in problems[:20]:
        log("Warning: " + msg)
    if not pairs:
        raise ValueError("No image/mask pairs found")
    train_pairs, val_pairs = ds.split_pairs(pairs, cfg["val_fraction"], cfg["seed"])
    with (run / "split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "group", "image", "mask"])
        for name, items in (("train", train_pairs), ("val", val_pairs)):
            for p in items:
                w.writerow([name, p.group, str(p.image), str(p.mask)])
    log(f"{len(pairs)} pairs in {len({p.group for p in pairs})} groups: "
        f"{len(train_pairs)} train, {len(val_pairs)} validation")
    train_refs = ds.load_references(train_pairs, cfg["size"], cfg["max_slices"], log, cfg["slab_half"],
                                    cfg["crop"])
    val_refs = ds.load_references(val_pairs, cfg["size"], cfg["max_slices"], log, cfg["slab_half"],
                                  cfg["crop"])
    if not train_refs:
        raise ValueError("No usable training slices (all references empty?)")
    log(f"{len(train_refs)} training slices, {len(val_refs)} validation slices at {cfg['size']} px")

    device = resolve_device(cfg["device"])
    names = ds.channels(cfg["consensus"], cfg["class_channels"])
    model, used = build_model(len(names), cfg["pretrained"], log, cfg["backbone"])
    model.to(device)
    log(f"Device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
        + f"; channels {names}; ImageNet init {used}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, cfg["epochs"]))
    amp = bool(cfg["amp"]) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    train_set, val_set = GroupSet(train_refs, cfg, True), GroupSet(val_refs, cfg, False)
    loader_args = dict(batch_size=cfg["groups_per_batch"], num_workers=cfg["workers"],
                       pin_memory=device == "cuda", persistent_workers=False)

    meta = dict(config=cfg, channels=names, imagenet_init=used, created=datetime.now().isoformat(),
                versions=dict(python=platform.python_version(), torch=str(torch.__version__),
                              numpy=str(np.__version__)),
                n_train_slices=len(train_refs), n_val_slices=len(val_refs))
    try:  # profile of the training data; method.py uses it to flag unsupported inputs
        meta["domain"] = domain.build_profile(train_pairs + val_pairs, cfg["max_slices"], log)
    except Exception as exc:
        log(f"Warning: no domain profile ({exc})")
    (run / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def save(name, metrics, epoch):
        torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                        # Plain JSON types only, so torch.load(weights_only=True) can read it.
                        meta=json.loads(json.dumps(dict(meta, epoch=epoch, metrics=metrics), default=float))),
                   run / name)

    def evaluate():
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for x, y in DataLoader(val_set, shuffle=False, **loader_args):
                b, k = y.shape
                with torch.autocast(device, enabled=amp):
                    out = model(x.to(device).flatten(0, 1)).float().view(b, k)
                preds.append(torch.sigmoid(out).cpu().numpy())
                trues.append(y.numpy())
        return group_metrics(np.concatenate(preds), np.concatenate(trues))

    history, best, best_epoch, stale = [], None, 0, 0
    fields = ["epoch", "train_loss", "train_mae", "val_mae", "val_spearman", "val_top1", "lr", "seconds"]
    with (run / "history.csv").open("w", newline="", encoding="utf-8") as hf:
        hw = csv.DictWriter(hf, fieldnames=fields)
        hw.writeheader()
        for epoch in range(1, cfg["epochs"] + 1):
            start = time.time()
            train_set.epoch = epoch
            model.train()
            loader = DataLoader(train_set, shuffle=True, drop_last=False, **loader_args)
            total = len(loader)
            losses, maes = [], []
            for step, (x, y) in enumerate(loader, 1):
                if stop is not None and stop.is_set():
                    break
                b, k = y.shape
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device, enabled=amp):
                    logits = model(x.flatten(0, 1)).float().view(b, k)
                pred = torch.sigmoid(logits)
                loss = (torch.nn.functional.mse_loss(pred, y)
                        + cfg["rank_weight"] * ranking_loss(logits, y, cfg["rank_margin"])
                        + (cfg["top1_weight"] * top1_loss(logits, y, cfg["top1_temperature"])
                           if cfg["top1_weight"] else 0))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(loss.item())
                maes.append((pred - y).abs().mean().item())
                if on_step:
                    on_step(step, total)
            stopped = stop is not None and stop.is_set()
            if not losses:
                break
            sched.step()
            row = dict(epoch=epoch, train_loss=float(np.mean(losses)), train_mae=float(np.mean(maes)),
                       lr=opt.param_groups[0]["lr"])
            if val_refs:
                v = evaluate()
                row.update(val_mae=v["mae"], val_spearman=v["spearman"], val_top1=v["top1"])
            row["seconds"] = round(time.time() - start, 1)
            history.append(row)
            hw.writerow(row)
            hf.flush()
            # Model selection: validation Spearman (ranking), then MAE; training loss if no validation.
            if val_refs:
                rho = row["val_spearman"] if not math.isnan(row["val_spearman"]) else -1
                score = (rho, -row["val_mae"])
            else:
                score = (-row["train_loss"], 0)
            if best is None or score > best:
                best, best_epoch, stale = score, epoch, 0
                save("best.pt", row, epoch)
            else:
                stale += 1
            save("last.pt", row, epoch)
            log("Epoch {epoch}/{n}  loss {train_loss:.4f}  train MAE {train_mae:.3f}".format(n=cfg["epochs"], **row)
                + ("  val MAE {val_mae:.3f}  Spearman {val_spearman:.3f}  top-1 {val_top1:.2f}".format(**row)
                   if val_refs else "") + f"  ({row['seconds']}s)")
            if on_epoch:
                on_epoch(dict(row, best_epoch=best_epoch))
            if stopped:
                log("Stopped by user after this epoch.")
                break
            if cfg["patience"] and stale >= cfg["patience"]:
                log(f"Early stop: no improvement for {cfg['patience']} epochs.")
                break
    summary = dict(run=str(run), best=str(run / "best.pt"), best_epoch=best_epoch,
                   epochs_run=len(history), last=history[-1] if history else None)
    (run / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    log(f"Best epoch {best_epoch}. Checkpoint: {run / 'best.pt'}")
    return summary


def install(checkpoint, target=WEIGHTS):
    """Copy a checkpoint to the default location read by method.py."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, target)
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="config.json from a previous run")
    p.add_argument("--images")
    p.add_argument("--masks")
    p.add_argument("--manifest")
    p.add_argument("--output")
    p.add_argument("--epochs", type=int)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"])
    p.add_argument("--install", action="store_true", help="Copy best.pt to methods/learned/weights/model.pt")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8")) if a.config else {}
    for key, value in (("image_dir", a.images), ("mask_dir", a.masks), ("manifest", a.manifest),
                       ("output", a.output), ("epochs", a.epochs), ("device", a.device)):
        if value is not None:
            cfg[key] = value
    summary = train(cfg)
    if a.install:
        print("Installed", install(summary["best"]))


if __name__ == "__main__":
    main()
