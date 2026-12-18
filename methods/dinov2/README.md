# Method 2 | DINOv2 segmentation quality assessment for microscopy

Given several candidate masks for the same microscopy image, the program measures how well each candidate agrees with the image features, then returns a ranking and the locations worth reviewing. Inference never reads human annotations. Reference annotations (GT) are used only to train the supervised ranker and to validate experimental results.

**Experiment notes** [Mask-only](MASK_ONLY.md) · [High-resolution tiling](TILING.md) · [Fusion](FUSION.md) · [Data and tool sources](../../references/DINOv2.md)

## 1 Choose an entry point

| Task | Entry point | Main output |
|---|---|---|
| Call from the project's main program | `python main.py --method dinov2` | Independent scores, 15 diagnostic values and full-size risk maps |
| Fixed-rule comparison for 2D or 3D | `python -m methods.dinov2` | Four sets of relative scores: whole image, tiles, Mask-only and fusion |
| Trained three-way SEM ranking | `python -m methods.dinov2.deploy` | Ranking scores, leader review advice, risk grids |

The main program's [default scorer](method.py) evaluates each candidate independently, combining boundary alignment, region separation and how well local features explain the mask. The eight-dimension research method below compares the candidates of one image with each other. Only `deploy` loads a supervised model. Score ranges and meanings differ between entry points and cannot be compared across images.

### Installation and input

Use Python 3.11 from the repository root. The first run of the weights command downloads two files and verifies their SHA-256. Inference then runs offline.

```bash
python -m pip install -r methods/dinov2/requirements.txt \
  -r methods/dinov2/requirements-extra.txt \
  transformers==4.57.6 scikit-learn==1.8.0
python -m methods.dinov2.weights
python -m methods.dinov2 --raw image.tif a.tif b.tif c.tif > scores.json
```

Provide a greyscale TIFF and non-negative integer masks in the same coordinate system and of the same size. 2D data is ordered YX and volumes ZYX; 0 is background. In 2D the classes are kept; in 3D all non-zero values are merged into foreground. Empty masks, masks without background and unregistered inputs are rejected. The four options of each official SEM sample include the human-proofread mask; remove it first with the preparation steps in the appendix.

In `scores.json`, read `scores.global` in the order of `candidates` and sort from high to low; keep all candidates tied for the top. Each row of `features.global` corresponds to one candidate. The other three score fields are independent; see the experiment notes.

## 2 From image to eight features

The [encoder](encoder.py) copies the greyscale image into three channels and runs a frozen ViT-S/14. Each patch yields a 384-dimensional vector. Masks are projected onto the same grid by area, keeping the foreground fraction at each position. All candidates share one image encoding. The [deep-feature implementation](deep.py) computes each foreground class present separately and then averages over classes.

| Order and field | Computation | Meaning |
|---|---|---|
| D1 edge | Cosine similarity between changes in neighbouring foreground fraction and layer-1 feature distance | Does the boundary follow visual change? |
| D2 separation | Cosine distance between final-layer foreground and background prototypes | Can inside and outside be told apart? |
| D3 coherence | Norm of the mean final-layer foreground unit vector | Is the selected region consistent? Under-segmentation can also score high |
| D4 predictability | Predict held-out regions from layer-6 prototypes of other spatial groups | Do same-class features recur elsewhere? |
| D5 attention | Difference in final-layer attention towards foreground from foreground and from background | Does model attention support the partition? |
| D6 graph | Normalised association on a 12-nearest-neighbour graph of layer-6 features | Do similar patches fall in the same region? |
| D7 agreement | Mean minus standard deviation of boundary agreement over the 12 layers | Is boundary evidence stable across layers? |
| D8 local | 1 minus the boundary-weighted error of predicting local fractions | Do similar neighbours support the local label? |

The fixed rule standardises each feature across the candidates of one image and takes the mean of the eight. In 2D the result is then mapped to 0–1; in 3D the relative value is kept. When a class is missed entirely, averaging over the classes present may hide that error.

## 3 Supervised ranking and Practical Equivalence

The [ranker](research.py) uses two grid widths, 36 and 60. For each scale the full model uses the eight features and 12 per-layer boundary scores, concatenated as raw values, standardised values and mean-removed values. An Extra Trees model with 256 trees learns to identify the candidate with the highest reference Dice within each image. Training holds out by batch, and the three candidates of one image always stay together. The model does not read candidate names or generator IDs.

```bash
python -m methods.dinov2.deploy --model "$OUT/full.json" \
  --raw image.tif --masks a.tif b.tif c.tif --out new_case
```

This needs a model produced by the appendix and an output directory that does not exist yet. `new_case/decision.json` contains `scores`, `records`, `large_gaps` and `decision`. Indices start at 0. Feature gaps beyond the 90th percentile of the training data are flagged; their direction still has to be judged from the image.

**Only candidates within 0.12 of the leader's score are checked.** For example, with 0.82, 0.77 and 0.30 only the first two are compared. With 0.82, 0.40 and 0.39 the result is clear immediately. When several candidates are close, each is compared with the leader and the most cautious conclusion is taken. This step does not change the ranking.

| Status | Conditions that must all hold between two candidates | Advice |
|---|---|---|
| equivalent | Class-mean Dice ≥ 0.99, boundary F1 ≥ 0.95, maximum relative area error ≤ 2% | Consider them interchangeable after checking downstream tolerance |
| similar | Not equivalent, but the three values are ≥ 0.95, ≥ 0.80 and ≤ 10% | Inspect the regions where they differ |
| different | Any other candidate close to the leader | Prioritise human review |

In 2D the boundary tolerance is a Chebyshev distance of 3 pixels. Only the full model on similar SEM scenes should explicitly add `--sem-calibration`. The confidence value estimates the historical success rate that the chosen mask has Dice ≥ 0.90 and is within 0.01 of the best, with add-one smoothing per status; it is not reported for fewer than 10 cases. It must not be read as a strict probability of being first, or as proof of scientific equivalence. Without calibration the value is left empty.

## 4 Local error heatmaps

| Entry point | Where to look | Spatial meaning |
|---|---|---|
| 2D unified entry | `global_risk_grids` and `global_review` in the JSON | One whole-image grid per candidate; review refers to the whole-image ranking |
| 2D supervised entry | `new_case/risk.npy` and `peak_yxyx` in the records | Dimension 0 is the candidate; peak boxes use original image coordinates |
| Default pipeline | `heatmaps` in the Python return value and [review_regions](review.py) | Full-size maps or volumes when the budget allows |

The 2D grid adds the neighbourhood fraction error to the class-direction conflict, clips to 0–1 and takes the maximum risk over classes. Higher values are more worth reviewing. Look at the peak box first, then check the inner and outer boundaries and missed regions. The grid resolution is limited, and interpolation cannot recover true pixel boundaries.

```python
import numpy as np
risk = np.load("new_case/risk.npy")
print(risk.shape)
print(np.unravel_index(risk.argmax(), risk.shape))
```

When heatmaps exceed the default pipeline's 128 MiB budget, full maps are omitted; candidates whose scoring was abandoned may also return empty maps. The example below obtains review locations from the default volume pipeline. The unified entry's 3D output provides only scores, features and effective coverage.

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

## 5 Full-volume evaluation of cryo-ET and placenta CT

```bash
python -m methods.dinov2 --raw cryo.tif --depth 8 a.tif b.tif c.tif > et.json
python -m methods.dinov2 --raw ct.tif --depth 16 a.tif b.tif c.tif > ct.json
```

The examples use three candidates; in practice pass all predictions for the same volume. The program reads the whole Z axis continuously and takes, per group of slices, the mean image and the foreground fraction. The last group is weighted by its actual number of slices. The longest side of the whole image is 20 tokens. Regions without foreground/background contrast get no weight, and `support` records the fraction of usable voxels. If a candidate has no usable evidence at all, the program raises an error.

This is 2.5D scoring; averaging along Z may hide errors in thin layers. Validation computes 3D metrics on the original voxels. The table below covers only the 7 official volumes with GT, 60 candidates in total; another 60 volumes without GT were not run.

| Official data | Coverage | Strict whole-image hits | Mean Dice of selected | Mean per-case best Dice |
|---|---|---:|---:|---:|
| CryoET | 5 cases, 515 slices, 8 candidates each | 0/5 | 0.8648 | 0.8867 |
| Placenta CT | 2 cases, 1,024 slices, 10 candidates each | 1/2 | 0.8314 | 0.9239 |

**Failure case WL011.** The internal coherence of candidate 190 is 2.90 standard deviations above the group mean. Its precision is 98.43% but its recall only 57.61%, giving Dice 0.7268. The best candidate, 039, has Dice 0.9119. Human review should also check similar tissue outside the mask, to avoid missing large parts of the target.

## 6 How to read the results

- Strict top-1 counts as correct when the highest GT Dice is chosen; predicted ties share the hit. Pairwise accuracy excludes pairs of truly equal quality, and predicted ties count half. Every image or volume has equal weight.
- Dice loss is the per-case best minus the selected. Composite quality is the mean of Dice, boundary F1 and 1 minus the relative size error. The size error is divided by the larger area or volume. In 2D the worst class's area error is used; in 3D the inner surface in the 6-neighbourhood, allowing one face-adjacent voxel.
- On the 169 official SEM images, with the full tree model holding out each of the 7 batches in turn: 112/169 strict hits, mean Dice 0.9741, and 90.53% of selections lose no more than 0.01. With composite quality instead, the best candidate changes on 29 images.
- 90 images enter leader review. The numbers meeting the proxy success criterion are equivalent 34/34, similar 37/37 and different 7/19. Group calibration is estimated on internal leave-batch-out predictions and validated on the outer held-out set. The sample is small and the metrics share overlapping information, so the first two groups must not be taken as always correct.
- On 3 external UroCell blocks (48 slices), the full tree model gets 24/48 strict hits with mean Dice 0.8346. A simplified tree model with eight features per scale gets 32/48 with mean Dice 0.8442. The slices are correlated and cannot be treated as 48 independent samples.

## Appendix Reproducing both rounds of experiments

In Bash, set the path variables first. `SEM_ROOT` contains data.csv, `KEY` points to the separate key.csv, and `OUT` is a new experiment directory with about 15 GiB free. The commands below keep candidate extraction separate from GT evaluation. They are needed only to retrain or to reproduce the reported metrics.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m methods.dinov2.sem_features prepare --root "$SEM_ROOT" --key "$KEY" --folder "$OUT"
python -m methods.dinov2.sem_features infer --folder "$OUT"
python -m methods.dinov2.sem_features freeze --folder "$OUT"
python -m methods.dinov2.sem_features reference --folder "$OUT"
python -m methods.dinov2.sem_study --folder "$OUT" --manifest "$OUT/inputs.json" --mapping "$OUT/evaluation.json"
python -m methods.dinov2.leader --folder "$OUT" --manifest "$OUT/inputs.json"
python -m methods.dinov2.ablate --folder "$OUT"
for i in 0 1 2; do
  python -m methods.dinov2.negative_control --folder "$OUT" --manifest "$OUT/inputs.json" --shard "$i"
done
python -m methods.dinov2.negative_control --folder "$OUT" --manifest "$OUT/inputs.json"
python -m methods.dinov2.deploy --folder "$OUT" --model "$OUT/full.json"
python -m methods.dinov2.deploy --folder "$OUT" --model "$OUT/no-agreement.json" --omit-agreement
```

To reproduce the external validation, check out UroCell into `$OUT/uro`. Only the full model provides numeric calibration. The simplified tree model can be exported with the commands below.

```bash
python -m methods.dinov2.deploy --folder "$OUT" --model "$OUT/summary-only.json" --summary-only
URO="$OUT/uro"
python -m methods.dinov2.urocell --root "$URO" --rules "$OUT/rules.json" --out "$OUT/external"
for i in 0 1 2; do
  python -m methods.dinov2.uro_ablation --root "$URO" --folder "$OUT" --block "$i"
done
```

The full-volume evaluation and the three experiment notes share the batch script below. Set `ET` and `CT` to the official data roots and `RUN` to a new output directory. Under `EXT`, place imagesTr, labelsTr, tomogram and annotation/Membrane following the published layouts. To reproduce only the official 3D results, keep just the function and the cryoet and ct lines; the external generation and shift experiments are not needed.

```bash
SEM="$OUT"
DEEP="$OUT"
python -m methods.dinov2.scale_run generate "$EXT" "$RUN"
run_scale_group() {
    python -m methods.dinov2.scale_run "$1" "$2" "$RUN" &&
    python -m methods.dinov2.scale_report "$1" "$2" "$RUN" --deep "$DEEP" &&
    python -m methods.dinov2.mask_control "$1" "$2" "$RUN" &&
    python -m methods.dinov2.mask_control "$1" "$2" "$RUN" --report
}
run_scale_group cryoet "$ET"
run_scale_group ct "$CT"
run_scale_group spleen "$EXT"
run_scale_group membrane "$EXT"
run_scale_group sem "$SEM/inputs.json"
run_scale_group uro "$DEEP"
python -m methods.dinov2.scale_shift "$EXT" "$RUN"
```

`scale_run` writes one JSON per case. `scale_report` writes checksums before reading test annotations, then produces candidate, per-case and summary CSVs for each group. `mask_control` produces an independent overlap control. `scale_shift` uses manually shifted annotations; its results are reported separately. For parallel extraction add `--workers N --shard i` to each group's `scale_run`, and evaluate only after all shards finish.
