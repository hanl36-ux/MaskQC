"""Optional postprocessing. Input masks can flag a review location, never change a score."""
import numpy as np


def review_regions(result, masks):
    """Yield visual risk peaks on priority slices, with local disagreement flags.

    Pass the original masks in input order. For instance masks compare only
    foreground occupancy: arbitrary instance IDs cannot be matched across models.
    """
    if not result["available"]:
        raise ValueError("No supported image evidence")
    details = result["details"]
    candidates = details["candidates"]
    if len(masks) != len(candidates):
        raise ValueError("Provide all masks in original order")
    semantic = details["mask_type"] == "semantic"
    for index, candidate in enumerate(candidates):
        for z in candidate["review_first"]:
            for region in candidate["slices"][z]["regions"]:
                peak = region.get("peak")
                if not peak:
                    continue
                y, x, bottom, right = peak["box_yxyx"]
                tiles = []
                for mask in masks:
                    plane = mask[z] if mask.ndim == 3 else mask
                    tile = plane[y:bottom, x:right]
                    tiles.append(tile if semantic else tile != 0)
                disputed = any(np.any(tile != tiles[0]) for tile in tiles[1:])
                yield dict(candidate_index=index, z=z, label=region["label"],
                           disputed=disputed, **peak)
