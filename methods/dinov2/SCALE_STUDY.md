# Full-volume DINOv2 experiments

These are offline research commands. The pipeline continues to use its
existing scorer. Frozen ViT-S/14 from the module's verified checkpoint supplies
all tokens. The input to the new rankers contains no ground truth, identity
fields, paths, model IDs or test-set fitted weights.

## What is being compared

* **Global** uses the [eight deep signals](DEEP_STUDY.md) on a single view.
  **Tiles** computes those signals independently on non-overlapping tiles.
  Both average the eight within-case z-scores. Tiling changes context,
  the set of classes present and the resolution together. It cannot isolate
  the effect of sampling density alone. **Fusion** averages the two
  restandardized score vectors. No tuning is involved.
* **Mask-only** uses no raw image. The 2D rendering has foreground weight
  0.6 and 5-pixel neighborhood interface weight 0.4. Relabeling nonzero
  classes leaves it unchanged. 3D uses foreground occupancy. At blocks 1,
  6 and 12 compute mean cosine similarity to each other mask over registered
  patches and average over peers. The three within-case z-scores have equal
  weight. This is a consensus estimate. Correlated failures can win.
  Two candidates necessarily tie. With fewer than three distinct predictions
  consider inspecting the inputs directly.
* **Peer Dice** is a post-hoc control for the consensus hypothesis. Average
  pairwise foreground Dice to all other candidates without accessing GT.
  For 2D average over each pair's union of present foreground classes.
* The previous supervised SEM forest scores are reused unchanged on 2D data
  for context. SEM uses held-batch scores and UroCell uses the prior frozen
  SEM model. Secondary combinations average standardized forest and tile or
  mask scores. No new forest was trained. No confidence calibration is
  transferred across tasks. Numerical ranking scores are relative to the
  available candidates and can be negative.

### Geometry

3D inputs are read at full ZYX extent. This is a **2.5D** approach using
contiguous axial means, without slice subsampling or center crops. CryoET
uses 8 slices per slab and CT uses 16, including shorter final slabs.
Masks use the corresponding fraction of foreground voxels. Each view
has 20 tokens on its longest side globally or per tile in a 2×2 layout
(approximately 40 across the whole plane). Mean pooling along Z can hide
small or thin errors. The encoder is 2D and does not learn 3D continuity.

The 2D global baseline is the stored width-60 fixed rule. SEM goes from
40×60 to 2×3 tiles of 28×28 tokens, giving 56×84. UroCell goes from
60×60 to 2×2 tiles of 40×40, giving 80×80 on a 256×256 source. Upsampling
adds no new physical detail. 2D mask-only uses width 36.

For each informative tile average across the present non-background classes,
then aggregate by source pixel area times the actual slab depth. A constant
image or a region without foreground/background contrast cannot provide
this evidence. Exclude its weight for that candidate. JSON support is the
fraction of source voxels in informative tiles. A candidate with zero
total support causes an error. 3D mask-only uses every slab weighted by
its actual depth. All 3D reference metrics use the original voxel grid.

## Data and independence

* Official [CryoET](https://zenodo.org/records/24830753) and
  [placenta](https://zenodo.org/records/24831145) use the seven labeled
  regression volumes in regression.json. No new independent test status
  is claimed. The remaining 42 and 18 unlabeled volumes were not run.
  [SEM](https://zenodo.org/records/24786597) uses three candidates after
  excluding the proofread option. Retain all official prediction slots,
  including exact duplicates. The prior SEM data and preprocessing are
  described in [DEEP_STUDY.md](DEEP_STUDY.md).
* External [Medical Segmentation Decathlon, Task09 Spleen](https://medicaldecathlon.com/)
  via [MedOtter](https://huggingface.co/datasets/MedOtter/msd-spleen/tree/6ba3d36fc2521cd079658f7787ccbb9f7d4185d7).
  Antonelli et al., 2022, [DOI](https://doi.org/10.1038/s41467-022-30695-9).
  Public labeled CT cases 22, 24–27 train three candidate generators.
  Cases 28–29 set their voxel thresholds. The ranking evaluation uses
  10, 12–14, 16–21. These are held-out cases of the public training
  collection. No private benchmark test answers were used. Candidates
  come from Gaussian NB, logistic regression and random forest with
  coarse CT intensity, position and contextual features. Volume-specific
  thresholds and fitting on evaluation cases are prohibited by this protocol.
  These are abdominal CTs with different anatomy from synchrotron placenta CT.
* External [Heebner et al., 2022](https://doi.org/10.5061/dryad.rxwdbrvct),
  [JoVE](https://doi.org/10.3791/64435), via
  [Dragonfly](https://huggingface.co/datasets/kassab11/Dragonfly_CryoET_dataset/tree/519da4acae6fa7567c89d61dd5c19f3705a2ca50).
  One 239-plane membrane annotation. Candidates come from the lowest
  1% of smoothed density and both 1% tails of a difference of Gaussians.
  No annotated points or ROI are supplied to those generators. These
  elementary candidates do poorly. An additional **post-hoc stress test**
  translates the reference 1, 4 and 9 voxels along X with zero fill, no
  unshifted candidate. It uses the same volume and deliberately constructed
  masks. It is reported separately from blind external validation.
* [UroCell](https://github.com/MancaZerovnikMekuc/UroCell) uses the same
  three held-out blocks and 48 saved sections as the earlier study. This
  external set has previously been examined. The sections are correlated.

## Reproduction

Use the dependencies and version pins from DEEP_STUDY.md, with each
external source in its published directory layout. Put the two external
3D sources in EXT (imagesTr, labelsTr, tomogram and annotation/Membrane).
Use a fresh directory RUN. ET and CT are roots accepted by loader.samples.
SEM is the directory containing inputs.json and evaluation.json. DEEP
contains the previous ranking.csv, UroCell checkout under uro/ and the
saved external/ outputs. Use the following commands from the repository root.

```bash
python -m methods.dinov2.weights
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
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

For inference only on aligned TIFFs without raw data, use

```bash
python -m methods.dinov2.scale a.tif b.tif c.tif --depth 8
```

Leaders are zero-based input indices. For CT set depth to 16. The 2D
path ignores depth. The volume path binarizes nonzero labels.

For parallel extraction, use --workers N and --shard 0 through N-1 for
scale_run on each cohort. Complete all shards before scale_report.
scale_report hashes the group outputs before loading its test references,
then checks for subsequent changes on reruns. It reports per-candidate
and per-case tables, with a separate cohort summary.

## Endpoints

Rank first, evaluate second. Strict Top-1 is credit for selecting a
maximum reference Dice candidate, splitting credit over tied predictions.
Random is the exact uniform expectation. Pair accuracy excludes equal-quality
pairs and gives half credit for tied scores. Each case has equal weight.
Regret is the best reference Dice minus selected Dice. Regret within 0.01
is a sensitivity analysis. It is not a validated equivalence test.

Secondary quality is the mean of foreground Dice, boundary F1 and one
minus relative size error. Size error divides absolute difference by the
larger size. 2D uses the prior semantic macro protocol and worst class area
error. 3D uses binary foreground, six-connected inner surfaces and tolerance
of one face-adjacent voxel. No isotropy or clinical distance is implied.

## Observed results

Each cell is strict hits followed by mean selected Dice. SEM has three
model candidates, CryoET eight and placenta ten. Each external case has
three generated predictions. Fractions below use the number of cases
in the second column. Only the peer Dice control on the membrane volume
had a tied first place.

| Data | Cases | Global | Tiles | Mask-only | Global + tiles | Peer Dice |
|---|---:|---:|---:|---:|---:|---:|
| CryoET | 5 | 0 / .8648 | 0 / .8668 | 2 / .8789 | 0 / .8648 | 2 / .8789 |
| Placenta CT | 2 | 1 / .8314 | 1 / .8314 | 0 / .8906 | 1 / .8314 | 0 / .8906 |
| SEM | 169 | 65 / .9630 | 59 / .9581 | 76 / .9492 | 68 / .9621 | 93 / .9512 |
| Spleen CT | 10 | 4 / .6377 | 4 / .5674 | 4 / .5872 | 2 / .5698 | 6 / .6132 |
| Membrane CryoET | 1 | 1 / .0778 | 0 / .0609 | 0 / .0609 | 1 / .0778 | 0.5 / .0693 |
| UroCell slices | 48 | 32 / .8468 | 29 / .8421 | 25 / .8461 | 33 / .8484 | 21 / .8435 |

* Official 3D includes 515 CryoET and 1,024 placenta slices, with all
  60 candidate Dice values matching the prior full-grid reference export.
  The two fixed consensus rules select identical leaders on all seven.
  Binary duplicates were retained in WL011 (035 and 073) and WL019
  (017 and 030). Repeated predictions can shift consensus.
* On WL011 the global and tile scores both put 190 first. It has 98.43%
  precision but 57.61% recall and Dice .7268 versus .9119 for 039.
  Foreground coherence for 190 is 2.90 standard deviations above the
  global candidate mean. A coherent subset can leave out substantial
  target material. The global and tiled rankers also agree on the best
  candidate for WL019. Two volumes cannot establish a reliable hit rate.
* The prior full SEM forest selected 112/169 with Dice .9741, versus
  98/169 and .9704 after averaging with tiles and 103/169 and .9640
  with mask-only. On UroCell the same three strategies scored 24, 30
  and 26 hits out of 48. The fixed global rule chose Gaussian NB on
  all 48 slices. Global + tiles changed one choice. On spleen CT always
  choosing random forest achieved 7/10 with Dice .6829, ahead of these
  fixed image-based scores. Generator-specific effects remain a concern.
* On the one external tomogram even the best filter has Dice .0778.
  Separately, in the translated-reference experiment only the tiled
  rule picked the smallest displacement (1 voxel, Dice .7794). Global,
  mask-only and peer Dice chose 4 voxels (.4053). This single constructed
  example motivates local review of alignment, with no demonstrated
  general improvement from replacing the ranking rule.
