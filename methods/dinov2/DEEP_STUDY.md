# Deep evidence for three-way SEM quality ranking

This is an opt-in 2D semantic experiment. The default pipeline and 3D scorer
remain unchanged. The research head uses **public SEM supervision** and
must be evaluated separately from frozen image-only rules. Check competition
eligibility before submission. No official masks, feature caches, annotations
or trained heads are committed.

## Reproduction

From the repository root, use Python 3.11, the module requirements and extras.
The experiment used PyTorch 2.8 CPU, transformers 4.57.6, scikit-learn 1.8.0,
nibabel 5.5.0 and the pinned ViT-S/14 weights. The Q/K implementation accesses
transformers internals. Pin the tested version when reproducing the run.
Allow 15 GiB for intermediate files. Use a fresh work directory per version.

```bash
python -m pip install -r methods/dinov2/requirements.txt -r methods/dinov2/requirements-extra.txt transformers==4.57.6 scikit-learn==1.8.0
python -m methods.dinov2.weights
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# SEM_ROOT contains data.csv. KEY is its separate key.csv. OUT must be fresh.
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

For parallel inference or reference extraction use one invocation per shard
with `--workers 4 --shard 0` through `--shard 3`. Wait for every shard before
the next phase. The preparation step separates the proofread path before
loading masks. The inference phase uses no key or reference. Reference
processing reuses image-only embeddings after candidate hashes are frozen.
All trained evaluations exclude the held batch, including its three masks per
image. Source specimens may span batches.

## Using a trained scorer on new inputs

```bash
python -m methods.dinov2.deploy --model "$OUT/full.json" --raw raw.tif \
    --masks m1.tif m2.tif m3.tif --out new_case
```

The JSON package contains tree arrays and no images. The export checks the
array implementation against sklearn. The output indices in decision.json are
zero-based, in input order. Tied leaders are all retained. Scores rank options
within an image. Do not interpret a high score as proof of acceptable quality.
risk.npy holds three coarse spatial review maps. The highest-risk rectangle is
in original image pixels, half-open yxyx. Localization accuracy is unvalidated.
Use `--sem-calibration` only to inspect approximate grouped rates for similar
SEM acquisitions with the full head. Omit that option under distribution
shift. There is no independently validated absolute reject threshold. A pair
of bad masks can be nearly identical. Never estimate a held-out score by
running the fully refitted export on development images.

## Evidence

DINO image tokens are shared across all candidates. Two full-image grids,
24×36 and 40×60 for the official images, are encoded independently. The grids
contain unit-normalized features from all 12 blocks. Project every foreground
class onto exact patch-area coverage, score the class, then macro-average over
classes present. Absence of a whole class can evade detection. Empty or full
masks with no contrast cannot be scored by this experimental API.

1. Edge alignment is the cosine between absolute coverage jumps and the
   block-1 cosine-distance field over adjacent tokens.
2. Separation measures cosine distance between foreground and background
   final-block prototypes.
3. Coherence measures the norm of the final-block mean foreground token.
4. Predictability compares average signed foreground/background margins
   from block 6. Each 5×5 spatial block is predicted from three other folds.
   Adjacent blocks can still share context through attention.
5. Attention measures foreground vs background probability of attending
   to foreground. Compute final block Q/K from block 11 after norm1, exclude
   self and CLS, softmax per head, then average heads.
6. Graph measures soft normalized association (one minus normalized cut)
   on a symmetric, nonnegative 12-neighbor block-6 graph.
7. Agreement is mean minus standard deviation of the 12 boundary alignments.
8. Local consistency is one minus boundary-weighted absolute coverage error
   using the three most similar other final tokens in a 7×7 neighborhood.

The 12 individual edge columns are also retained. Removing D7 removes only
its summary. Removing D1 also removes the duplicate block-1 edge column.
Feature gaps above other batches' 90th percentile are diagnostic flags.
High and low feature values do not establish the direction of quality.
There are no geometric or file identity inputs to the ranking head.

## Endpoints and selection

The primary endpoint is picking the maximum foreground macro Dice against
the withheld proofread, using the union of present labels. The secondary
endpoint gives equal weight to that Dice, boundary F1 at a Chebyshev tolerance
of three pixels, and one minus the largest relative area error across labels.
These weights and thresholds are experimental, not biological equivalence
limits. Tied winners split credit equally. Fixed-generator rows are only
selection baselines. Their runner-up order is unspecified.

For each grid, compare all 255 nonempty subsets using mean within-image
standardized score and mean rank. Report the development maximum separately
from choosing a new combination on the other six batches. Logistic regression
uses within-image standardized features. Extra Trees uses raw values, z-scores
and centered values (256 trees, minimum leaf 4, seed 725). No generator IDs
are provided. In a separate diagnostic, test if the same representations
identify the generator. A negative control rotates images within each batch
and refits the head. The bootstrap resamples images with the fitted out-of-fold
predictions fixed. It does not address all batch or model selection uncertainty.

Only options within 0.12 score units of the leader enter the review gate.
Compare each leader against close alternatives. Keep the least favorable
relation. Equivalence uses macro Dice ≥0.99, boundary F1 ≥0.95 and worst
area error ≤0.02. The intermediate category uses 0.95, 0.80 and 0.10.
Other close alternatives prompt expert review. The proxy endpoint is selected
Dice ≥0.90 and loss ≤0.01. For the full forest, fit inner five-batch models
to predict each of the six remaining batches. Estimate each category's success
rate from those predictions with add-one smoothing, at least ten cases.
The outer batch is excluded throughout. The no-PE comparator pools the same
close cases. The gate never changes ranking.

## External check

[UroCell](https://github.com/MancaZerovnikMekuc/UroCell), commit
`4bab22add57dd00dacb7ecffae2205e6d1422299`, CC BY-NC-SA 4.0.
Žerovnik Mekuč et al., 2020, [DOI](https://doi.org/10.1016/j.compbiomed.2020.103693).
Use corresponding voxel indices. Source and annotation NIfTI headers disagree
on spacing magnitude. Check shape, direction and origin. No physical distance
is inferred. Do not interpret slices as independent subjects.

```bash
python -m methods.dinov2.urocell --root "$URO" --rules "$OUT/rules.json" --out "$OUT/external"
for i in 0 1 2; do
  python -m methods.dinov2.uro_ablation --root "$URO" --folder "$OUT" --block "$i"
done
```

The first two sorted mitochondrial blocks supply generator training and
threshold-selection slices. The other three supply 16 fixed sections each.
The three generators are pixel classifiers (Gaussian NB, logistic, random
forest) on smoothed intensities, texture and Laplacian responses. They are
not published UroCell predictions or perturbed references. The scoring models
are frozen on SEM. Empty or full predictions are assigned the lowest score.
The test labels are read after saving predictions. The two secondary
ablations reuse those saved masks and verify the full model's scores.

## Findings on public development images

Three candidate masks per image, 169 images, 507 unique pairs. All prior
reference Dice values matched exactly. Replacing Dice by the composite
target changed the best candidate on 29 images. The target is exploratory.
A single feature that is *closer* to the proofread is not necessarily larger
for good masks. At width 60, D4 and D6 were closer to the reference for
the best than the worst mask in 145/169 cases, yet maximizing D4 alone
only selected 52/169 winners.

| Rule | Top-1 | Pair accuracy | Mean Dice |
|---|---:|---:|---:|
| Uniform choice | 33.33% | 50.00% | 0.9470 |
| Always generator 1 | 58.58% | — | 0.9431 |
| Previous independent V2 | 40.83% | 61.54% | 0.9681 |
| Eight equal standardized scores | 38.46% | 54.64% | 0.9630 |
| Best of 1,020 rules on the same development set | 46.15% | 60.36% | 0.9724 |
| Reselect on six batches, evaluate seventh | 36.69% | 53.06% | 0.9597 |
| Logistic head, held batches | 42.60% | 59.37% | 0.9676 |
| Full Extra Trees, held batches | 66.27% | 77.51% | 0.9741 |
| Composite-trained Extra Trees, held batches | 63.91% | 74.95% | 0.9742 |
| Remove D7 summary, held batches | 67.46% | 77.71% | 0.9734 |
| Remove raw layer scores, held batches | 65.09% | 79.49% | 0.9750 |

Best individual boundary layers were block 3 at width 36 and block 9 at
width 60 (42.01% each). The development winner used width 60 with D1, D2,
D5, D6, D7 and D8. The D7 ablation is an exploratory maximum, only two
additional wins over the full model after checking many variants. The
primary full model scored 112/169. Its image-level paired bootstrap gain
over always picking generator 1 had a 95% interval of −1.78 to +16.57
percentage points. The full model selected nine masks below Dice 0.90
versus 32 for generator 1. Identity was recoverable in 73.96% of the
generator audit. The mismatched image control still scored 57.40% after
refitting. Mask style and generator-specific shortcuts are plausible.

The full model marked 141 large feature differences on 31 images. After
deduplication 51 of 63 marked pairs were ranked correctly. The leader
gate ran on 90 images. Of those, 34/34 equivalent, 37/37 intermediate,
and 7/19 different cases met the proxy quality criterion. The other
79 images bypassed the gate, and 75 met the criterion. Nested conditional
Brier loss was 0.0552 against 0.1217 for the pooled close-case baseline.
These are not estimates of strict winner confidence or actual research
outcome equivalence. The proxy and gate both depend on overlap, so strong
agreement is unsurprising. Retain review for consequential decisions.

## UroCell results and limits

All 48 mitochondrial sections had foreground and three valid predictions.
The generators were Gaussian NB, logistic regression and random forest,
with empirical Top-1 rates 66.67%, 10.42% and 22.92% respectively.
The full SEM forest achieved 24/48 (50.00%), pair accuracy 71.53% and
mean Dice 0.8346. The D7 ablation also achieved 24/48. The eight-score
fixed rule achieved 32/48 but always selected Gaussian NB. The forest
using only eight scores per scale (no 12 extra layer columns) picked NB
30 times, logistic 11 times and RF 7 times. It achieved 32/48, pair
accuracy 77.78% and mean Dice 0.8442. Always using NB reached Dice 0.8468.
No tested selector beat this constant baseline on both endpoints.
This is exploratory evidence of domain dependence. No calibration was
transferred to UroCell, and no claim of specimen-level generalization
is justified. Keep the separately reserved Lucchi test volume untouched.

To export the compact eight-score variant:

```bash
python -m methods.dinov2.deploy --folder "$OUT" --model "$OUT/summary-only.json" --summary-only
```

Only full.json has the conditional SEM calibration. For the two ablation
models the gate returns an interpretation without a numeric probability.
