import csv
import hashlib
import json
import secrets
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw

if __package__:
    from .perturbation import OPS, dice, perturb, check
else:
    from perturbation import OPS, dice, perturb, check

BANDS = [(0.9, 1), (0.75, 0.9), (0.5, 0.75), (0, 0.5)]
MODES = ["Balanced (cycle 4 bands)", "Any score", "0.90–1.00", "0.75–0.90", "0.50–0.75", "0–0.50"]


def compare(a, b, score, path):
    z = None
    if a.ndim == 3:
        z = int(np.argmax([np.count_nonzero(x != y) for x, y in zip(a,b)]))
        a, b = a[z], b[z]
    colors = np.zeros((*a.shape, 3), np.uint8)
    colors[(a != 0) & (a == b)] = (240,244,248)
    colors[(a != 0) & (b == 0)] = (255,67,79)
    colors[(a == 0) & (b != 0)] = (28,222,151)
    colors[(a != b) & (a != 0) & (b != 0)] = (255,209,32)
    img = Image.fromarray(colors)
    w,h = img.size
    panel = Image.new("RGB", (max(w,530), h+68), "#101725")
    panel.paste(img, ((panel.width-w)//2,34))
    draw = ImageDraw.Draw(panel)
    title = f"{path.stem}    Macro Dice {score:.4f}"
    if z is not None:
        title += f"    Z={z} (most changed)"
    draw.text((12,9), title, fill="white",font_size=15)
    for x,t,c in [(12,"Unchanged","white"),(158,"Removed","#ff434f"),(285,"Added","#1cde97"),(395,"ID changed","#ffd120")]:
        draw.text((x,h+42),t,fill=c,font_size=15)
    panel.save(path)
    return z


def create(mask, source, dest, count=10, low=1, high=12, seed=None,
           mode=0, mix=True, ops=OPS, max_drop=3, progress=None, local=False, adaptive=False, intra=False, holes=True, cuts=True):
    check(mask)
    if not mask.any():
        raise ValueError("No foreground. Select a different label map.")
    if not 1 <= low <= high or count < 1 or max_drop < 1 or (not ops and not (intra and holes and cuts)):
        raise ValueError("Check the count, strength range and selected operations.")
    seed = secrets.randbits(32) if seed is None else seed
    rng = np.random.default_rng(seed)
    spatial = local or intra or adaptive
    if spatial:
        if __package__:
            from .local_errors import components, apply_local
            from .adaptive import within_object
        else:
            from local_errors import components, apply_local
            from adaptive import within_object
        if adaptive and high > 50:
            raise ValueError("Adaptive strength must be between 1 and 50 percent.")
        items = components(mask)
        if intra:
            enabled = list(ops)
            if holes:
                enabled.append("hole")
            if cuts:
                enabled.append("cut")
            if len(set(enabled)) < 2:
                raise ValueError("Choose two or more operations for within-object edits.")
        elif local and (len(items) < 2 or len(set(ops)) < 2):
            raise ValueError("Local mix requires two components and operations. Try Within-object mix.")
        def spatial_trial(trial_seed):
            if intra:
                return within_object(mask,items,enabled,low,high,trial_seed,adaptive)
            if adaptive and not local:
                trial_rng = np.random.default_rng(trial_seed)
                op = str(trial_rng.choice(ops))
                if op == "drop":
                    amount = int(trial_rng.integers(1,max_drop+1))
                    candidate = perturb(mask,op,amount,trial_seed)
                    return candidate,[dict(op=op,radius=amount,seed=trial_seed)]
                return apply_local(mask,items,[op],low,high,trial_seed,True,True)
            return apply_local(mask,items,ops,low,high,trial_seed,adaptive)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    (dest/"diff").mkdir()
    (dest/"masks").mkdir()
    seen = set()
    saved = hits = 0
    with (dest/"scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["source","candidate","seed","steps_op_radius_seed","target","in_target",
                         "macro_dice","dice_by_id","changed_pixels","preview_z","local_changes","local_seed"])
        for i in range(count):
            band = BANDS[i%4] if mode == 0 else None if mode == 1 else BANDS[mode-2]
            best = None
            for attempt in range(12):
                if progress:
                    progress(i+1,count,attempt+1)
                if spatial:
                    sub = int(rng.integers(2**32))
                    b, records = spatial_trial(sub)
                    if len(records) < (2 if local or intra else 1):
                        continue
                    steps = [[r["op"],r["radius"],r["seed"]] for r in records]
                else:
                    records = []
                    n = 2 if mix and len(ops)>1 and rng.random()<0.5 else 1
                    steps = []
                    b = mask
                    for op in rng.choice(ops,n,replace=False).tolist():
                        radius = int(rng.integers(1,max_drop+1) if op=="drop" else rng.integers(low,high+1))
                        sub = int(rng.integers(2**32))
                        b = perturb(b,op,radius,sub)
                        steps.append([op,radius,sub])
                if not b.any() or np.array_equal(mask,b):
                    continue
                digest = hashlib.blake2b(np.ascontiguousarray(b),digest_size=16).digest()
                if digest in seen:
                    continue
                score, details = dice(mask,b)
                hit = band is None or band[0] <= score < band[1]
                error = 0 if hit else min(abs(score-x) for x in band)+1e-12
                if best is None or error < best[0]:
                    best = error,steps,score,details,digest,records,sub
                if hit:
                    break
            if best is None:
                continue
            error,steps,score,details,digest,records,sub = best
            if error and spatial:
                b, records = spatial_trial(sub)
            elif error:
                b = mask
                for op,radius,sub in steps:
                    b = perturb(b,op,radius,sub)
            seen.add(digest)
            stem = f"{i+1:03d}_" + "_".join(f"{op}{r}" for op,r,_ in steps)
            if spatial:
                stem = f"{i+1:03d}_" + ("within" if intra else "local" if local else "adaptive")
            name = stem+".tif"
            tifffile.imwrite(dest/"masks"/name,b,photometric="minisblack",
                             metadata={"axes":"ZYX" if b.ndim==3 else "YX"})
            z = compare(mask,b,score,dest/"diff"/(stem+".png"))
            writer.writerow([source,name,seed,json.dumps(steps),str(band or ""),not error,score,
                             json.dumps(details),np.count_nonzero(mask!=b),z,json.dumps(records),sub if spatial else ""])
            f.flush()
            saved += 1
            hits += int(not error)
    return saved,hits,seed

