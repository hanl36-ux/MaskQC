import importlib
import copy
import numpy as np

METHODS = ("traditional", "dinov2", "learned")
# Order in which a method is trusted for the recommended ranking (validated results first).
PRIORITY = ("learned", "traditional", "dinov2")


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


CALIBRATED = ("high", "medium", "low")


def combine(results, priority=PRIORITY):
    """Recommended ranking from the per-method results of run_pipeline, by a fixed rule.

    Scores are not averaged across methods. They are uncalibrated, and on held-out SEM images
    (batches 04-07, machine candidates only) every fused rule we tested ranked worse than the
    learned method alone: equal z-score mean, rank mean, cross-validated weights, and overriding
    the learned pick when the other two methods agree.

    The recommendation is the ranking of the first method in `priority` that is available and
    scored the input with its own model (no fallback). If every available method fell back, the
    first available one is used. A review flag is raised when:
      - the recommending method, or a method before it in `priority`, used a fallback (input unlike
        its training data);
      - its calibrated ranking confidence is "low" (held-out SEM: 53% of low-confidence picks were
        the true best, against 93% of high-confidence picks);
      - it has no calibrated confidence (rule-based methods) and most other methods put a different
        candidate first.
    When a calibrated method recommends, disagreement of the other methods is reported in `notes`
    but does not raise the flag: on held-out SEM the learned pick was right on 71% of the images
    where both other methods disagreed with it, above its 65% overall."""
    usable = {n: r for n, r in results.items() if r.get("available") and r.get("ranking")}
    fell_back = lambda n: bool(usable[n].get("details", {}).get("fallback"))
    primary = next((n for n in priority if n in usable and not fell_back(n)), None)
    if primary is None:
        primary = next((n for n in priority if n in usable), None)
    tops = {n: r["ranking"][0] for n, r in usable.items()}
    if primary is None:
        return dict(primary=None, ranking=[], top=None, confidence=None, review=True, tops=tops,
                    reasons=["No method produced a ranking"], notes=[])
    top, reasons, notes = tops[primary], [], []
    conf = usable[primary].get("details", {}).get("confidence")
    level = conf.get("level") if isinstance(conf, dict) else None
    calibrated = level in CALIBRATED
    for n in priority[:priority.index(primary)] if primary in priority else []:
        if n in usable and fell_back(n):
            reasons.append(f"{n}: input outside the training domain, so {primary} recommends instead")
    if fell_back(primary):
        reasons.append(f"{primary}: input outside the training domain; scores are the "
                       f"{usable[primary]['details']['fallback']} fallback")
    if level == "low":
        reasons.append(f"{primary}: low ranking confidence (the top two candidates are close)")
    others = {n: t for n, t in tops.items() if n != primary}
    disagree = sorted(n for n, t in others.items() if t != top)
    if disagree:
        text = ("Other methods put a different candidate first: "
                + ", ".join(f"{n} -> {others[n]}" for n in disagree))
        if not calibrated and len(disagree) > len(others) / 2:
            reasons.append(text.replace("Other", "Most other", 1))
        else:
            notes.append(text)
    return dict(primary=primary, ranking=list(usable[primary]["ranking"]), top=top,
                confidence=level, review=bool(reasons), reasons=reasons, notes=notes, tops=tops)
