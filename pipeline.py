import importlib
import copy
import numpy as np

METHODS = ("traditional", "dinov2", "learned")


def validate(result, method, image, n):
    if result["method"] != method or type(result["available"]) is not bool:
        raise ValueError("Invalid method or status")
    if not isinstance(result["details"], dict):
        raise ValueError("details must be a dict")
    if not result["available"]:
        if result["scores"] is not None or result["heatmaps"] is not None or not result["details"].get("reason"):
            raise ValueError("Unavailable requires null outputs and a reason")
        return []
    scores = np.asarray(result["scores"])
    if scores.shape != (n,) or scores.dtype.kind not in "iuf" or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Expected one finite score in [0,1] per mask")
    if len(result["heatmaps"]) != n:
        raise ValueError("Missing heatmap slots")
    for h in result["heatmaps"]:
        if h is not None and (not isinstance(h, np.ndarray) or h.shape != image.shape or
                              h.dtype.kind != "f" or not np.all((h >= 0) & (h <= 1))):
            raise ValueError("Invalid heatmap")
    return sorted(range(n), key=lambda i: -float(scores[i]))


def run_pipeline(image, masks, metadata, methods=METHODS):
    ids = metadata["candidate_ids"]
    if not masks or len(ids) != len(masks) or len(set(ids)) != len(ids):
        raise ValueError("Need distinct candidate IDs matching masks")
    if image.ndim not in (2, 3) or image.dtype != np.float32 or not np.all((image>=0)&(image<=1)):
        raise ValueError("Expected normalized float32 YX or ZYX")
    if any(m.shape != image.shape or m.dtype != np.int32 or m.min()<0 for m in masks):
        raise ValueError("Invalid mask shape or dtype")
    arrays = [a.view() for a in [image, *masks]]
    for a in arrays:
        a.flags.writeable = False
    out = {}
    for name in methods:
        if name not in METHODS:
            raise ValueError(name)
        try:
            module = importlib.import_module(f"methods.{name}.method")
            result = module.evaluate(arrays[0], arrays[1:], copy.deepcopy(metadata))
            order = validate(result, name, image, len(masks))
            out[name] = dict(result, ranking=[ids[i] for i in order])
        except Exception as exc:
            out[name] = dict(method=name, available=False, scores=None, heatmaps=None,
                             ranking=[], error=f"{type(exc).__name__}: {exc}", details={})
    return out
