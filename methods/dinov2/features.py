"""Feature schema for downstream ranking. No candidate or label identifiers as inputs."""
import math

PATCH_FEATURES = (
    "cos_inner_outer", "cos_boundary_inner", "cos_boundary_outer",
    "edge", "region_separation", "explained_variance",
    "inner_variance", "boundary_variance", "outer_variance",
)
FEATURE_NAMES = PATCH_FEATURES + (
    "global_score", "local_score", "scale_gap", "support_fraction",
    "adjacent_foreground_cosine", "image_score",
)


def mean(values):
    valid = [v for v in values if v is not None]
    return math.fsum(valid) / len(valid) if valid else None


def summarize(rows):
    """Average classes within slices, then slices. Null is distinct from zero."""
    summaries = []
    for row in rows:
        regions = row["regions"]
        stats = {}
        for key in PATCH_FEATURES + ("score",):
            name = "global_score" if key == "score" else key
            stats[name] = mean(r.get("global", {}).get(key) for r in regions)
        stats["local_score"] = mean(r.get("local_score") for r in regions)
        stats["scale_gap"] = mean(
            abs(r["local_score"] - r["global"]["score"]) for r in regions
            if r.get("local_score") is not None and r["global"]["score"] is not None
        )
        stats["adjacent_foreground_cosine"] = row.get("adjacent_foreground_cosine")
        stats["image_score"] = row["score"]
        summaries.append(stats)
    features = {k: mean(s.get(k) for s in summaries) for k in FEATURE_NAMES}
    features["support_fraction"] = sum(r["score"] is not None for r in rows) / len(rows)
    return features
