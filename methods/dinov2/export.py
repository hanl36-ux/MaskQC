"""Export per-mask features for a fixed, already inspected regression cohort."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

from loader import load, samples
from pipeline import run_pipeline


# Positive list only. Never discover test cases by scanning for annotations.
REGRESSION = json.loads(Path(__file__).with_name("regression.json").read_text(encoding="utf-8"))


def verify_source(sample, cohort):
    name, raw, masks = sample
    if len(masks) != {"sem": 4, "cryoet": 8, "ct": 10}[cohort]:
        raise ValueError(f"Incomplete or unexpected candidate set for {name}")
    with raw.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if digest != REGRESSION[cohort][name]:
        raise ValueError(f"Source mismatch for {name}. Check the split and archive.")


def select(records, cohort, requested):
    allowed = set(REGRESSION[cohort])
    chosen = set(requested) if requested else allowed
    if chosen - allowed:
        raise ValueError(f"Outside regression cohort: {sorted(chosen - allowed)}")
    indexed = {}
    for sample in records:
        name = sample[0]
        if name in chosen:
            if name in indexed:
                raise ValueError(f"Duplicate sample: {name}")
            indexed[name] = sample
    if chosen - indexed.keys():
        raise ValueError(f"Missing samples: {sorted(chosen - indexed.keys())}")
    return [indexed[k] for k in sorted(chosen)]


def extract(sample):
    image, masks, meta = load(sample)
    if meta["preview"]:
        raise ValueError("Full images or volumes required")
    result = run_pipeline(image, masks, meta, methods=["dinov2"])["dinov2"]
    if not result["available"]:
        raise RuntimeError(result.get("error") or result["details"]["reason"])
    result.pop("heatmaps")
    return dict(metadata=meta, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--cohort", choices=REGRESSION, required=True)
    parser.add_argument("--sample", action="append", help="Repeat for a subset")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    records = select(samples(args.root), args.cohort, args.sample)
    args.out.mkdir(parents=True, exist_ok=True)
    for sample in records:
        target = args.out / (sample[0] + ".json")
        if target.exists():
            raise FileExistsError(target)
        verify_source(sample, args.cohort)
        payload = json.dumps(extract(sample), allow_nan=False)
        with target.open("x", encoding="utf-8") as f:
            f.write(payload)
        print(target, flush=True)


if __name__ == "__main__":
    main()
