"""Evaluate a complete frozen cohort. Test references belong only in this module."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .deep import compare
from .research import credit
from .scale_external import ct_read, et_read
from .scale_run import cases
from .sem_study import read, save

COUNTS = {"sem": 169, "uro": 48, "ct": 2, "cryoet": 5, "spleen": 10, "membrane": 1}


def surface(mask):
    """Six-connected inner boundary including the outer field of view."""
    core = mask.copy()
    for axis in range(3):
        a = np.moveaxis(core, axis, 0)
        b = np.moveaxis(mask, axis, 0)
        a[0] = a[-1] = False
        a[1:] &= b[:-1]
        a[:-1] &= b[1:]
    return mask ^ core


def expand(mask):
    out = mask.copy()
    for axis in range(3):
        a = np.moveaxis(out, axis, 0)
        b = np.moveaxis(mask, axis, 0)
        a[1:] |= b[:-1]
        a[:-1] |= b[1:]
    return out


def volume_quality(masks, ref):
    """Full voxel Dice, one-voxel boundary F1 and relative volume error."""
    truth = surface(ref)
    near = expand(truth)
    size, n = np.count_nonzero(ref), np.count_nonzero(truth)
    if not size:
        raise ValueError("Empty volume reference")
    for m in masks:
        if m.shape != ref.shape or m.dtype != bool or ref.dtype != bool:
            raise ValueError("Expected aligned binary volumes")
        mass = np.count_nonzero(m)
        b = surface(m)
        p = np.count_nonzero(b & near) / max(1, np.count_nonzero(b))
        r = np.count_nonzero(expand(b) & truth) / n
        yield (
            2 * np.count_nonzero(m & ref) / (size + mass),
            2 * p * r / max(p + r, 1e-12),
            abs(mass - size) / max(size, mass),
        )


def quality(group, root, out, record, ids):
    from tifffile import imread

    name, raw, paths = record
    if group == "sem":
        info = read(root.with_name("evaluation.json"))[name]
        if (
            ids != [f"sem-{s}_labels" for s in info["slots"]]
            or info["excluded"] in info["slots"]
            or Path(info["truth"]) in paths
        ):
            raise ValueError("Inconsistent SEM exclusion")
        ref = imread(info["truth"])
        return [compare(imread(p), ref) for p in paths], info["models"]
    if group == "uro":
        import nibabel as nib

        path, z = paths
        ref = (
            np.asarray(nib.load(root / "uro/mito/binary" / raw.name).dataobj[:, :, z])
            > 0
        )
        return [compare(m, ref) for m in np.load(path)], ids
    if group in ("ct", "cryoet"):
        (ref_path,) = (raw.parent.parent / "sample_groundtruth").glob(name + "_gt.tif*")
        ref = imread(ref_path) > 0
        masks = (imread(p) > 0 for p in paths)
    else:
        ref = ct_read(root, paths, True) if group == "spleen" else et_read(root, True)
        masks = np.load(out / f"{name}.npz")["masks"]
    return list(volume_quality(masks, ref)), ids


def zscore(vector):
    s = np.asarray(vector)
    return (s - s.mean()) / max(1e-7, s.std())


def measure(scores, values):
    a = np.asarray(scores, float)
    dice, boundary, error = np.asarray(values).T
    if (
        a.shape != dice.shape
        or not np.isfinite(a).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Bad scores or reference metrics")
    multi = (dice + boundary + 1 - error) / 3
    hit, w = credit(a, dice)
    i, j = np.triu_indices(len(a), 1)
    valid = dice[i] != dice[j]
    delta = a[i] - a[j]
    pair = np.where(abs(delta) <= 1e-12, 0.5, (delta > 0) == (dice[i] > dice[j]))
    return {
        "top1": hit,
        "pair": pair[valid].mean() if valid.any() else np.nan,
        "dice": w @ dice,
        "oracle": dice.max(),
        "regret": dice.max() - w @ dice,
        "within01": w @ (dice.max() - dice <= 0.01 + 1e-12),
        "boundary": w @ boundary,
        "error": w @ error,
        "multi_top1": credit(a, multi)[0],
        "multi": w @ multi,
    }


def freeze(group, out, records):
    files = [out / f"{r[0]}.json" for r in records]
    if len(set(files)) != COUNTS[group] or len(files) != COUNTS[group]:
        raise ValueError("Incomplete or duplicated cohort")
    if group in ("spleen", "membrane"):
        files += [out / f"{r[0]}.npz" for r in records]
    digest = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files
    )
    lock = out / f"{group}.sha256"
    if lock.exists():
        if lock.read_text() != digest:
            raise ValueError("Predictions changed after reference access")
    else:
        with lock.open("x") as f:
            f.write(digest)


def prior(group, deep):
    if group == "sem":
        previous = {}
        with (deep / "ranking.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                previous.setdefault(r["image"], []).append(r)
        return previous
    if group == "uro":
        return {
            f"uro-{r['block']}-{r['z']}": r
            for r in read(deep / "external/external.json")
        }
    return {}


def evaluate(group, root, out, deep=None):
    records = list(cases(group, root))
    freeze(group, out, records)
    previous = prior(group, deep if group == "sem" else root)
    rows, candidates = [], []
    for record in records:
        name, _raw, paths = record
        result = read(out / f"{name}.json")
        ids = result["ids"]
        if group in ("ct", "cryoet") and ids != [p.stem for p in paths]:
            raise ValueError("Candidate order mismatch")
        values, labels = quality(group, root, out, record, ids)
        scores = result["scores"]
        cluster = name
        if group == "sem":
            prev = previous[name]
            if labels != [v["model"] for v in prev]:
                raise ValueError("Generator order mismatch")
            cluster = prev[0]["batch"]
            scores["global"] = [float(v["fixed"]) for v in prev]
            scores["previous_forest"] = [float(v["forest_oof"]) for v in prev]
            old = [float(v["dice"]) for v in prev]
        elif group == "uro":
            prev = previous[name]
            cluster = prev["block"]
            scores["global"] = prev["scores"]["fixed"]
            scores["previous_forest"] = prev["scores"]["forest_dice"]
            old = prev["dice"]
        if previous:
            np.testing.assert_allclose(
                old, np.asarray(values)[:, 0], atol=1e-10, rtol=0
            )

        # Predefined equal weight, rescaling each score across the current options.
        scores["fusion"] = (zscore(scores["global"]) + zscore(scores["tiles"])) / 2
        if previous:
            for branch in ("tiles", "mask"):
                scores["forest_plus_" + branch] = (
                    zscore(scores["previous_forest"]) + zscore(scores[branch])
                ) / 2
        scores["random"] = np.zeros(len(ids))
        for key, vector in scores.items():
            selected = np.isclose(vector, np.max(vector), atol=1e-12, rtol=0)
            best = np.asarray(values)[:, 0] == np.max(np.asarray(values)[:, 0])
            rows.append(
                dict(
                    group=group,
                    cluster=cluster,
                    case=name,
                    mode=key,
                    pick="/".join(np.array(labels)[selected]),
                    best="/".join(np.array(labels)[best]),
                    **measure(vector, values),
                )
            )
        for i, (q, b, e) in enumerate(values):
            candidates.append(
                dict(
                    group=group,
                    cluster=cluster,
                    case=name,
                    slot=ids[i],
                    generator=labels[i],
                    dice=q,
                    boundary=b,
                    error=e,
                    **{k: s[i] for k, s in scores.items() if k != "random"},
                )
            )
    summary = []
    for key in scores:
        subset = [r for r in rows if r["mode"] == key]
        stats = {
            k: np.nanmean([r[k] for r in subset])
            for k in rows[0]
            if k not in {"group", "cluster", "case", "mode", "pick", "best"}
        }
        print(
            group, key, " ".join(f"{k}={v:.5f}" for k, v in stats.items()), flush=True
        )
        summary.append(dict(group=group, mode=key, n=len(subset), **stats))
    for key, table in (
        ("cases", rows),
        ("candidates", candidates),
        ("summary", summary),
    ):
        save(out / f"{group}-{key}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=COUNTS)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--deep", type=Path)
    evaluate(**vars(parser.parse_args()))
