"""Extract ranking signals into a fresh directory, without reading test references."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from .export import select, verify_source
from .scale import planar, volume
from .scale_external import CT_IDS, ET_IDS, TEST, ct_read, et_read


def generate(root, out):
    from .scale_external import ct_masks, ct_models, et_masks

    models = list(ct_models(root))
    print("Thresholds", [float(t) for _, t in models], flush=True)
    for i in TEST:
        masks = list(ct_masks(ct_read(root, i), models))
        np.savez_compressed(out / f"ct{i}.npz", masks=masks)
    np.savez_compressed(out / "dragon.npz", masks=list(et_masks(et_read(root))))


def cases(group, root):
    from loader import samples

    if group in ("cryoet", "ct"):
        yield from select(samples(root), group, [])
    elif group == "sem":
        for name, info in sorted(json.loads(root.read_text()).items()):
            if len(info["masks"]) != 3:
                raise ValueError("Expected three predictions with proofread removed")
            yield name, Path(info["raw"]), list(map(Path, info["masks"]))
    elif group == "uro":
        for path in sorted((root / "external").glob("*.npy")):
            block, z = path.stem.rsplit("-", 1)
            yield "uro-" + path.stem, root / "uro/data" / block, (path, int(z))
    elif group == "spleen":
        for i in TEST:
            yield f"ct{i}", root, i
    elif group == "membrane":
        yield "dragon", root, None


def extract(group, record, out):
    from tifffile import imread

    from loader import load

    name, raw, paths = record
    if group == "sem":
        image, masks, metadata = load(record)
        return dict(ids=metadata["candidate_ids"], **planar(image, masks))
    if group == "uro":
        import nibabel as nib

        path, z = paths
        image = np.asarray(nib.load(raw).dataobj[:, :, z], dtype=np.float32)
        image = (image - image.min()) / np.ptp(image)
        return dict(ids=CT_IDS, **planar(image, np.load(path)))
    if group in ("cryoet", "ct"):
        verify_source(record, group)
        image, _, _ = load((name, raw, []))
        masks = [imread(p) > 0 for p in paths]
        ids = [p.stem for p in paths]
    else:
        masks = np.load(out / f"{name}.npz")["masks"]
        if group == "membrane":
            image, ids = et_read(raw), ET_IDS
        else:
            image, ids = ct_read(raw, paths), CT_IDS
            image = (image - image.min()) / np.ptp(image)
    depth = 8 if group in ("cryoet", "membrane") else 16
    return dict(ids=ids, **volume(image, masks, depth=depth))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group",
        choices=["generate", "cryoet", "ct", "sem", "uro", "spleen", "membrane"],
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("invalid shard")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.group == "generate":
        generate(args.root, args.out)
        return
    items = list(cases(args.group, args.root))
    if not items:
        raise ValueError("No cases found")
    for record in items[args.shard :: args.workers]:
        start = monotonic()
        result = extract(args.group, record, args.out)
        payload = json.dumps(result, allow_nan=False)
        with (args.out / (record[0] + ".json")).open("x") as f:
            f.write(payload)
        print(record[0], round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
