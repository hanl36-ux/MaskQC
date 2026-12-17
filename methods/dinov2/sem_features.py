"""Prepare, extract then freeze 3-candidate SEM features before offline reference analysis."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import tifffile
from loader import load, samples
from .deep import tokens, Evidence, compare
from .export import select, verify_source


def prepare(root, key, out):
    """Evaluation-side routing only. No generator or truth values in inference manifest."""
    with key.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    roles = {r["image_id"]: r for r in rows}
    records = select(samples(root), "sem", [])
    if len(rows) != len(roles) or set(roles) != {s[0] for s in records}:
        raise ValueError("Key and dataset differ")
    inputs, references = {}, {}
    for record in records:
        verify_source(record, "sem")
        name, raw, paths = record
        role = roles[name]
        slots = dict(zip("ABCD", (str(p.resolve(strict=True)) for p in paths)))
        if len(set(slots.values())) != 4 or sorted(role[k] for k in slots) != [
            "model_1",
            "model_2",
            "model_3",
            "proofread",
        ]:
            raise ValueError("Expected three distinct outputs and one proofread")
        (gt,) = [k for k in slots if role[k] == "proofread"]
        rest = [k for k in slots if k != gt]
        inputs[name] = dict(raw=str(raw.resolve()), masks=[slots[k] for k in rest])
        references[name] = dict(
            truth=slots[gt], excluded=gt, slots=rest, models=[role[k] for k in rest]
        )
    if {v["truth"] for v in references.values()} & {p for v in inputs.values() for p in v["masks"]}:
        raise ValueError("Proofread appears in inputs")
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [("inputs", inputs), ("evaluation", references)]:
        with (out / f"{name}.json").open("x") as f:
            json.dump(obj, f)


def freeze(out):
    paths = sorted((out / "candidates").glob("*.json"))
    if len(paths) != 338:
        raise ValueError("Complete both widths before freezing")
    with (out / "frozen.sha256").open("x") as f:
        for p in paths:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  candidates/{p.name}\n")


def extract(out, offline, shard, workers):
    manifest = json.loads((out / "inputs.json").read_text())
    if offline:
        if not (out / "frozen.sha256").exists():
            raise ValueError("Freeze first")
        references = json.loads((out / "evaluation.json").read_text())
    folder = out / ("reference" if offline else "candidates")
    folder.mkdir(exist_ok=True)
    for n in sorted(manifest)[shard::workers]:
        raw = Path(manifest[n]["raw"])
        im, _, _ = load((n, raw, []))
        paths = [references[n]["truth"]] if offline else manifest[n]["masks"]
        masks = [tifffile.imread(p) for p in paths]
        if not offline and len(masks) != 3:
            raise ValueError("Need exactly three masks")
        for width in (36, 60):
            p = out / f"{n}-{width}.npz"
            dest = folder / f"{n}-{width}.json"
            if dest.exists():
                continue
            digest = hashlib.sha256(raw.read_bytes()).hexdigest()
            if not offline:
                z, att = tokens(im, width)
                np.savez(p, features=z, attention=att, source=digest)
            else:
                with np.load(p) as saved:
                    if digest != saved["source"]:
                        raise ValueError("Source changed")
                    z, att = saved["features"], saved["attention"]
            ev = Evidence(z, att, im.shape)
            records, maps = zip(*(ev.describe(m) for m in masks))
            if not offline:
                np.save(dest.with_suffix(".npy"), np.stack(maps))
            dest.write_text(json.dumps(records, allow_nan=False))
        if offline:
            rows = [compare(tifffile.imread(p), masks[0]) for p in manifest[n]["masks"]]
            (folder / f"{n}.json").write_text(json.dumps(rows))
        print(n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "infer", "freeze", "reference"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.phase == "prepare":
        if not args.root or not args.key:
            parser.error("prepare requires --root and --key")
        prepare(args.root, args.key, args.folder)
    elif args.phase == "freeze":
        freeze(args.folder)
    else:
        if not 0 <= args.shard < args.workers:
            parser.error("Invalid shard")
        extract(args.folder, args.phase == "reference", args.shard, args.workers)
