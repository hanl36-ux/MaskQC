"""Post-hoc registration stress test. The three shifts share a reference shape."""

import argparse
import json
from pathlib import Path

import numpy as np

from .mask_control import overlap
from .scale import volume
from .scale_external import et_read
from .scale_report import measure, volume_quality
from .sem_study import save


def shifted(reference, delta):
    if not 0 < delta < reference.shape[-1]:
        raise ValueError("Expected a positive shift inside the field")
    mask = np.zeros_like(reference)
    mask[..., delta:] = reference[..., :-delta]
    return mask


def main(root, out):
    ref = et_read(root, True)
    shifts = (4, 9, 1)
    masks = [shifted(ref, step) for step in shifts]
    raw = et_read(root)
    result = volume(raw, masks, depth=8)
    result["scores"]["overlap"] = overlap(masks, False).tolist()
    with (out / "shift.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    q = list(volume_quality(masks, ref))
    rows = []
    for mode, s in result["scores"].items():
        leaders = [str(d) for d, v in zip(shifts, s) if max(s) - v <= 1e-12]
        rows.append(dict(mode=mode, pick="/".join(leaders), **measure(s, q)))
    save(out / "shift-summary.csv", rows)
    save(
        out / "shift-detail.csv",
        [
            dict(
                shift=step,
                dice=q[i][0],
                boundary=q[i][1],
                error=q[i][2],
                **{k: v[i] for k, v in result["scores"].items()},
            )
            for i, step in enumerate(shifts)
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    main(**vars(parser.parse_args()))
