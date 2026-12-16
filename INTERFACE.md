# MaskQC interface v1
Each methods/<name>/method.py exports evaluate(image, masks, metadata).
One call processes one raw image with ALL candidate masks in their original order.

- image is a read-only float32 ndarray, min-max normalized per loaded image to [0,1]. Constant images become zeros. YX or ZYX.
- masks is a list of read-only int32 arrays, same shape, nonnegative IDs. Preserve IDs and background 0. Never assume a fixed count.
- metadata includes sample_id, ndim, mask_type (binary, semantic or instance), candidate_ids, background, spacing (axis order or None), preview, full_shape.
- No answers or references enter this API. IDs only identify results. Preview slices are for debugging only.

Return a dict with method (folder name), available (bool), scores (N finite numbers in [0,1], higher is better), heatmaps (N entries, each None or a same-shape float array in [0,1], higher means more suspicious), details (JSON-safe dict).
Unavailable returns scores=None, heatmaps=None, available=False, details={"reason":"..."}.
Pipeline ranks descending by score, stable input order on ties. Never pre-sort scores. Unavailable methods have empty ranking. Exceptions appear in error and CLI exits nonzero after other methods run.
Scores are method-specific and uncalibrated. Compare within-image rankings. Never average across methods by default.
CLI omits heatmaps. Use pipeline.run_pipeline(image, masks, metadata) for full output.
