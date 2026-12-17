# MaskQC · Frozen DINOv2 image evidence

Algorithm 2 evaluates each supplied segmentation against the image. The same
mask has the same score whether it is alone or accompanied by other candidates.
No fitting, reference labels, model IDs, agreement weights or candidate-count
switch enter this score. The traditional and learned methods remain independent.

## Run from the repository root

Use Python 3.11. For a CPU-only machine install the appropriate PyTorch wheel
first if needed. Compressed official TIFF stacks may need the extra codecs.

```sh
python -m pip install -r methods/dinov2/requirements.txt
python -m pip install -r methods/dinov2/requirements-extra.txt
python -m methods.dinov2.weights
python main.py --method dinov2
python main.py --volume --method dinov2
python -m unittest discover -s tests -p 'test_dinov2*.py' -v
python -m methods.dinov2.benchmark --split dev
```

Only the explicit weights command contacts Hugging Face. It checks the two
SHA-256 digests in weights.py. To reuse existing files, set MASKQC_DINOV2_DIR
to the directory with config.json and model.safetensors. Inference uses the
pinned [ViT-S/14 checkpoint](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)
in CPU evaluation mode with gradients disabled. The score is unavailable with
a reason when assets are missing. Tests using simulated embeddings validate
geometry and invariants. PretrainedCPU exercises the actual weights and
reports a skip when prerequisites are missing. The procedural benchmark
measures ranking against known perturbations only.

## How the score works

1. Replicate normalized grayscale across three channels and apply the pretrained
   normalization. Clamp the full field's long side to 448–518 pixels, preserve
   aspect ratio and replicate-pad the bottom/right to a multiple of 14.
   Encode once per informative plane. Retain first-block and last-block 384-D
   tokens, excluding CLS. Candidate regions project to exact area fractions
   on the patch grid, excluding padding.
2. Weight horizontal/vertical first-block cosine distances by the absolute
   change in coverage to obtain edge evidence E. For final tokens, pool
   normalized prototypes on the boundary, just inside and just outside.
   Interior coverage is at least 90%, exterior at most 10%. Use a two-patch
   band and handle boundaries between pure patches explicitly. With cosine
   distances d = 1 − cosine, S = (2 d_io + d_bi + d_bo) / 8.
3. Remove a Gaussian trend (sigma 5 patches) from both coverage and early
   features. R² is the squared norm of their weighted covariance divided by
   coverage variance times total feature variance. Each view scores
   sqrt(R² × (0.75 E + 0.25 S)). These are heuristic within-image scores.
4. For downsampled images, also sample up to two disjoint 224-pixel windows
   centered on boundary-rich tiles. Average the full score and the mean of
   supported local scores. If global support is insufficient, try up to two
   56-pixel windows around dense foreground instead. Combine their mean with
   sqrt(E × R²) by geometric mean when both global terms exist. Otherwise use
   the supported local mean. Each local crop resizes to long side 392, with
   up to 16 views cached per slice. Sparse sampling can miss distant errors.
5. Average supported foreground IDs per slice, then supported slices equally.
   Binary masks use nonzero foreground. Semantic and instance IDs are assessed
   separately. Record missing evidence for empty, full, constant, tiny or
   unsupported regions. A fully unsupported candidate has null image_score,
   abstained=true, no heatmap and interface score 0. If all abstain, the
   method is unavailable. Review missing evidence before interpreting ties.

## Inspect results and pass features to the integration owner

```python
from loader import demo
from pipeline import run_pipeline
from methods.dinov2.review import review_regions

image, masks, meta = demo(volume=True)
result = run_pipeline(image, masks, meta, methods=["dinov2"])["dinov2"]
if not result["available"]:
    raise RuntimeError(result.get("error") or result["details"]["reason"])
details = result["details"]
for name, c in zip(meta["candidate_ids"], details["candidates"]):
    print(name, dict(zip(details["feature_names"], c["feature_vector"])))
print(result["ranking"])
print(list(review_regions(result, masks)))
```

The feature vector has 15 entries in the order declared by features.py.
Nine global statistics cover three cosines, edge evidence, separation, R²
and three within-region token variances. The remaining entries are global
score, local score, absolute scale gap, fraction of supported slices,
adjacent foreground cosine and final image score. Null means unmeasured.
The adjacent cosine compares pooled final tokens of the foreground union on
consecutive supported planes only. It is a diagnostic feature for Algorithm 3.
It assumes voxel adjacency and does not impose a smoothness preference.
Exclude the final score when training a combiner if it duplicates its inputs.

Dense heatmaps show one minus local edge evidence on mask transitions and zero
elsewhere, taking the maximum across scales and classes. They are review
signals, not calibrated probabilities. The CLI omits arrays. Above 128 MiB
for the batch, use per-region peak boxes and review_first (roughly 10% of
planes, unresolved first, then low scoring). Coordinates are zero-based
[y0,x0,y1,x1] with exclusive ends. Optional review_regions flags peaks where
candidates disagree without altering features, heatmaps or rankings. For
instance IDs only foreground occupancy is comparable across masks. Shared
errors and missing objects with no predicted boundary can go undetected.

## Evaluation and data separation

Use the original archives linked from the root README. Place data.csv beside
data/ for SEM. For 3D keep image/ and segmentations/ together. Give each run
a new output directory. Use one or more --sample flags to restrict the run.

```sh
python -m methods.dinov2.export --cohort sem --root PATH_TO_SEM --out outputs/sem --sample img_0001
python -m methods.dinov2.export --cohort cryoet --root PATH_TO_CRYOET --out outputs/cryoet
python -m methods.dinov2.export --cohort ct --root PATH_TO_CT --out outputs/ct
```

The regression exporter requires the published sample IDs, original raw TIFF
hashes and expected candidate counts. Re-encoded TIFF files will fail this
check. The generic pipeline can still evaluate new images for a later test.
Exports contain scores and features in original candidate order and the
ranking in descending score order. Keep outputs outside version control.
Freeze predictions before an evaluator uses references. Never score a preview.

| Source | Use |
|---|---|
| [SEM](https://zenodo.org/records/24786597), 169 public images | Regression only, four candidates per image |
| [CryoET](https://zenodo.org/records/24830753), five public reference volumes | Regression only, eight candidates per volume |
| [CT](https://zenodo.org/records/24831145), two public reference volumes | Regression only, ten candidates per volume |
| Other official 3D volumes | Outside this run. Unlabelled cases cannot establish reference accuracy |
| Organizers' second 169 SEM images | Reserved for final blind evaluation, unavailable locally |
| [Lucchi EM](https://www.epfl.ch/labs/cvlab/data/data-em/) test volume | Reserved external test source. Leave untouched until the protocol is frozen |

The team has already examined outcomes on all 176 regression cases. Do not
use them for training or claim independent generalization. Keep every source
specimen, all its slices, crops and perturbations together. Before external
testing confirm license, specimen independence, candidate provenance and
label correspondence with the data owner. Do not tune on final results.
