# Implementation guide

These are recommended starting points for the three independent methods. Experimentally justified alternatives are welcome. Follow INTERFACE.md for the public API.

## Common inputs and outputs
Use evaluate(image, masks, metadata). Preserve candidate order and label IDs. Images are normalized float32 YX or ZYX. Check mask_type before treating labels as classes or instances. Return one quality score in [0,1] per candidate. Treat scores as method-specific until calibrated. Heatmaps may initially be a list of None entries. Record formulas, scales, aggregation and limitations in details and module documentation.

## Traditional method
Work in methods/traditional on feature/traditional.
Start with multiscale image gradients sampled near mask boundaries. Compare local boundary evidence with nearby image regions to reduce image-wide contrast dependence.
Build inner, boundary and outer bands using erosion and dilation. Compare intensity and local texture using locally normalized statistics. For thin membranes, inspect boundary-versus-neighbour evidence as well as inner-versus-outer evidence.
Measure each semantic foreground class separately and document aggregation. Preserve instance IDs. Handle empty classes and objects too small for the selected bands explicitly.
Candidate agreement may provide an auxiliary score. Exclude the candidate itself from comparisons. Agreement is correlated across models and can favour a shared mistake.
Add 3D continuity only after the 2D path works. Account for natural object appearance, disappearance and branching. Use spacing when supplied and document voxel-based fallback.
Evaluate a documented fixed-weight baseline first. Select weights using development data. Check shifted, eroded and dilated synthetic examples, then held-out real predictions.
Avoid assuming a universal circularity, size or smoothness optimum.

## DINOv2 method
Work in methods/dinov2 on feature/dinov2.
Recommended baseline is a frozen pretrained DINOv2 ViT-S/14. Follow the model's preprocessing specification and cache image patch embeddings across candidates.
Track crop, resize and padding transforms so mask regions map to the correct embedding coordinates. Treat grayscale channel conversion explicitly. A 3D baseline may aggregate per-slice evidence and must report which slices were sampled.
Pool features inside, along and just outside candidate boundaries. Test cosine-distance or local feature-change scores. Region contrast is a hypothesis to validate, particularly when vesicle interiors resemble background.
Handle tiny masks and thin membranes through local crops or mark insufficient feature support. Document scale choices and slice/class aggregation.
Provide dependency and weight setup instructions. Lazy-load packages and weights. Support CPU when feasible. Missing assets should produce available=False with a reason.
Report actual model inference separately from tests using simulated embeddings. Compare performance on held-out examples with known quality.

## Learned quality estimator
Work in methods/learned on feature/learned.
Reuse the existing perturbation tools. Pair each external reference mask with its raw image. Split by specimen or original volume before generating variants. Keep related slices and perturbations in one split.
Generate variants and record the actual macro_dice from scores.csv. Check in_target and achieved quality distribution. Requested strength alone is unsuitable as a quality target.
The existing dice() averages over nonzero label IDs in the union. IDs must correspond between candidate and reference. Document class/instance interpretation. Independently renumbered instances require matching.
Create a training manifest containing raw image, reference mask, candidate mask, source ID, split and actual quality target. Keep reference masks available to training/evaluation code only.
Train an independent small image-and-mask quality model. Choose and document a 2D or 3D architecture based on the available external data and hardware. For slice-based processing, make training targets consistent with aggregation at inference.
Connect trained inference to method.py using the existing API. Explain checkpoint loading and missing-weight behaviour.
Validate on unseen source samples and, where feasible, real model predictions. Measure quality-prediction error and within-image ranking accuracy. Synthetic-error performance and cross-modality performance need separate measured results.

## Dependencies and completion
Keep method dependencies in methods/<name>/requirements.txt and format/GUI extras in requirements-extra.txt. Add tests/test_<name>*.py. Shared tests must work with root dependencies only.
Run module tests, shared checks and full-suite integration when dependencies are installed. Include a positive test confirming available=True for completed inference. Record unavailable dependencies and unexecuted checks.
