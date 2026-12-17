# Training the Learned quality model

The Learned method predicts the quality (Macro Dice) of a candidate mask from the raw image and the mask, without a reference at inference. It is trained on images with trusted reference masks: external data, and official ground truth on a declared training split. Results are reported only on held-out images or volumes that were never used for training or model selection. At inference it never reads `key.csv`, ground truth, file names or candidate IDs. Do not train on public source datasets of the official data, because they may contain the held-out images.

## How it works

1. **Pairing.** External images are matched to reference masks by file name, or listed in a manifest CSV.
2. **Split by specimen.** Pairs are split into training and validation by `group` (the source specimen) before any candidate is generated, so slices and variants of one specimen never appear on both sides. Without a manifest each file is its own group.
3. **Slices.** Images and masks are resized so the long side equals the input size (padding bottom/right). Volumes contribute up to *Max slices per volume* evenly spaced Z slices that contain foreground (2.5D slice-wise training).
4. **Candidates.** For every reference slice a group of candidates is synthesised on the fly with the perturbation tool's own operations, so the tool and training stay consistent. Each candidate picks one enabled placement mode:
   - *Whole mask*: one or two errors on the whole mask (dilation, erosion, translation, boundary jitter, object removal, false-positive blobs, holes).
   - *Local mix*: `local_errors.apply_local`, different errors on different connected components (at least two edits).
   - *Within-object mix*: `adaptive.within_object`, disjoint edits on one connected component, including enclosed holes and branch cuts (at least two edits). Works on continuous tissue and branched structures.

   *Adaptive strength* turns the strength fields into percentages (1 to 50) of the local object diameter (`adaptive.py`), so thin and thick structures receive comparable damage. *Balance target Dice bands* cycles candidates through the bands of `random_masks.BANDS` ([0.90,1), [0.75,0.90), [0.50,0.75), [0,0.50)); each candidate gets *Trials per candidate* attempts and keeps the closest result. Some groups include the unchanged reference. For volumes, *3D slab half-depth* N > 0 perturbs 2N+1 neighbouring slices in 3D and keeps the centre slice, so Z shifts and slice-to-slice inconsistencies are learned (the slab is resized in XY only, so one Z step is one original slice). The target is always the **actual** Macro Dice of the centre slice against the reference (`perturbation.dice`), never the requested strength.
5. **Inputs.** Per candidate: image, candidate foreground, candidate label boundaries and, optionally, a *consensus* channel: the leave-one-out mean foreground of the other candidates in the group. Consensus needs no reference, so it is equally available at inference.
6. **Model and loss.** ResNet18 (optionally ImageNet-initialised) with an adapted input stem and one output. Loss = MSE between the sigmoid output and Dice, plus a pairwise logistic ranking loss among candidates of the same image (the challenge ranks candidates per image).
7. **Model selection.** Validation candidates are fixed across epochs. `best.pt` maximises the mean within-group Spearman correlation (MAE breaks ties). Without validation the training loss is used.

## Prepare data

Either put images and masks in two folders with matching names:

~~~text
images/cell_01.tif     labels/cell_01_mask.tif
images/cell_02.png     labels/cell_02_label.png
images/tomo_A.tif      labels/tomo_A_seg.tif      (3D ZYX works too)
~~~

Mask names may end in `_mask`, `_masks`, `_label`, `_labels`, `_seg`, `_segmentation`, `_gt`, `_groundtruth`, `_annotation`, `_ref` or `_reference`. Images and masks may also share one folder; files with such a suffix are then treated as masks.

Or write a manifest CSV (paths relative to the CSV). Use `group` to keep all files of one specimen together:

~~~text
image,mask,group
raw/s1_z000.tif,gt/s1_z000.tif,specimen1
raw/s1_z010.tif,gt/s1_z010.tif,specimen1
raw/s2.tif,gt/s2.tif,specimen2
~~~

Images: TIFF, PNG, JPG, BMP, NPY, single-array NPZ, NIfTI. Colour images are converted to grayscale. Masks: any format read by `mask_io.py`; integer labels with background 0 (binary, semantic or instance). Image and mask shapes must match.

## Train with the GUI

~~~sh
python -m methods.learned.train_gui        # from the repository root; on Windows double-click TrainRun.cmd
~~~

1. Choose the data folders (or a manifest) and an output folder, then **Check data**. The log lists pair count, unmatched files, shapes, label content and the train/validation split.
2. Adjust settings. Hover over a label for an explanation. **Save config** and **Load config** store settings as JSON.
3. **Start training.** The log, progress bar and plot (training loss, validation Spearman and MAE) update live. **Stop** ends after the current batch and keeps the checkpoints.
4. **Use best model in pipeline** copies `best.pt` to `methods/learned/weights/model.pt`. `python main.py` then reports the learned method as available.

Each run writes a new folder `learned_YYYYmmdd_HHMMSS` with `best.pt`, `last.pt`, `config.json`, `history.csv`, `split.csv` and `summary.json`. Checkpoints contain the configuration, so inference uses the same input size, channels and slice count. Weights are git-ignored; do not commit them.

## Train from the command line

~~~sh
python -m methods.learned.train --images DIR --masks DIR --output runs [--epochs 30] [--device cuda] [--install]
python -m methods.learned.train --manifest data.csv --output runs
python -m methods.learned.train --config runs/learned_.../config.json      # repeat a run
~~~

## Use a trained model (prediction GUI)

~~~sh
python -m methods.learned.predict_gui      # on Windows double-click PredictRun.cmd
~~~

- **Model**: the installed `weights/model.pt` is selected by default; *Browse* picks any `best.pt`. The panel shows epoch, input size, channels and the synthetic validation metrics stored in the checkpoint.
- **Dataset folder**: choose the folder containing extracted datasets (`image/` + `segmentations/`, or `data.csv` for SEM) and *List samples*. *Score selected* ranks one sample; *Score all -> CSV* and *Selected -> CSV* write one row per candidate (`sample_id, ndim, shape, n_candidates, rank, candidate_id, score, slices_used, weights, error`). *Volume slices to read* limits memory by reading only the central slices; leave it blank for full volumes.
- **Custom files**: one raw image and several candidate masks of the same shape, from any supported format.
- Click a ranked candidate to preview it over the image (green foreground, red label boundaries; volumes show the slice with the most foreground).

The tool only predicts. It never reads `key.csv`, `sample_groundtruth` or references; candidate IDs only label the rows. Evaluate a frozen prediction CSV separately.

## Inference

`method.py` loads `MASKQC_LEARNED_WEIGHTS` if set, otherwise `methods/learned/weights/model.pt`, otherwise the model groups in the folder `methods/learned/weights/`. Without PyTorch or weights it returns `available=False` with a reason. For volumes it scores up to the trained *Max slices per volume* evenly spaced slices with foreground in any candidate and averages per candidate. Heatmaps are not produced yet.

**Ensemble.** `MASKQC_LEARNED_WEIGHTS` may list several checkpoints separated by `os.pathsep` (`;` on Windows, `:` on Linux and macOS). Their logits are averaged; `details["ensemble"]` gives the count. Train the members with the same settings and different seeds.

**Model groups.** One model rarely covers every kind of data, so several ensembles can be installed side by side, one per kind of data. Put each ensemble in its own subfolder of the weights folder, for example:

```
methods/learned/weights/
  1_sem/      seed42.pt seed7.pt seed123.pt   (2D SEM phase maps)
  2_volume/   model.pt                        (3D volumes)
```

or separate groups with `|` in `MASKQC_LEARNED_WEIGHTS` (checkpoints inside a group are still separated by `os.pathsep`). For each input the groups are checked in name order with the domain check below, and the first group that accepts the input scores it; `details["group"]` names it and `details["domain"]["groups"]` lists every group checked. If no group accepts the input, `MASKQC_LEARNED_DOMAIN` applies as for a single model.

**Released weights.** The default `1_sem` ensemble (seeds 42, 7, 123) uses the evaluated recipe, retrained on all 169 official SEM images (batches 01–07, proofread masks as references, 20% internal validation split for early stopping; best epochs 8, 6 and 13). It has no held-out SEM data. The evaluated ensemble, trained on batches 01–05 and scored on 06–07, is released separately as `maskqc_learned_weights_evaluated_sem.zip`. `2_volume` is trained on all 7 annotated volumes; its numbers come from leave-one-volume-out models.

**Modes.** Without `MASKQC_LEARNED_WEIGHTS`, `MASKQC_LEARNED_MODE` picks the installed models: `machine` (default, `weights/`) ranks machine-made candidates only; `with_proofread` (`weights/with_proofread/`) is for candidate sets that also contain a human-proofread mask. The two need different models: a model trained on machine candidates does not recognise a proofread mask (held-out SEM, 4 candidates including the proofread: Spearman 0.42, top-1 16%, consensus 0.53 / 20%), while a model trained with proofread masks mostly learns to find them (machine candidates only: 0.65 / 56%). `details["mode"]` reports the mode used.

**Test-time augmentation** (8 flips/rotations per window, logits averaged) is on by default because it was the rule chosen on held-out data; `MASKQC_LEARNED_TTA=0` turns it off.

**Confidence.** `details["confidence"]` gives the gap between the two highest logits and a level (high / medium / low) from thresholds stored in `confidence.json` next to the model group (`{"low": x, "high": y, "source": "..."}`). Thresholds are fixed on held-out data; without the file the level is `uncalibrated`. The level says how clearly the first candidate beats the second. It is not a quality estimate: near-equal candidates can be equally good or equally bad. Measured on SEM (machine candidates, thresholds from the dev split, checked once on the final split): top-1 correct for high / medium / low = 81% / 59% / 53% on dev and 86% / 64% / 53% on final.

**Domain check.** A model ranks well only on data like its training data (a model trained on multi-class SEM phase maps scored Spearman 0.02 on binary GUV masks, where the consensus scored 0.94). Training stores a profile of the training references in the checkpoint (`domain.py`): dimensionality, number of label IDs, foreground fraction, connected regions per megapixel and plane size. At inference an input is outside the domain when its dimensionality differs, its label count is outside the training range, or another feature is more than a factor 2 beyond the training range. Only the image and the candidate masks are used. `MASKQC_LEARNED_DOMAIN` sets what happens then:

| Value | Result for an out-of-domain input |
|---|---|
| `consensus` (default) | Scores are the reference-free consensus (mean pairwise Dice); `details["fallback"] = "consensus"` and `details["domain"]["reasons"]` say why |
| `unavailable` | `available=False` with the reasons |
| `off` | The learned score is returned anyway |

For checkpoints trained before this feature, write the profile next to the file: `python -m methods.learned.domain MANIFEST.csv path/to/best.pt` (creates `best.pt.domain.json`). Checkpoints without a profile are not checked.

## Settings worth tuning first

| Setting | Guidance |
|---|---|
| Input size | 256 suits most 2D data. Thin structures (vesicles, membranes) may need 384 to 512 so errors of one or two pixels remain visible after resizing. |
| Min/max strength | In pixels at training resolution, or percent of object diameter with Adaptive strength. Check that the achieved Dice spans the range you care about (see `methods/learned/README.md`, "Strength depends on the dataset"). |
| Candidates per group | Match the number of predictions you expect per image (4 to 10 in the challenge). |
| Ranking loss weight | 1 balances regression and ranking. Increase if ranking matters more than calibrated values. |
| Placement modes | Keep all three for varied errors. Within-object mix is the only mode that edits a single connected structure (tissue, branches). |
| Balance target Dice bands | Spreads labels across quality levels. Achieved scores still lean high when errors are mild; check `history.csv` and raise Max strength if the low band is rare. |
| 3D slab half-depth | 0 for 2D data. 2 to 4 for volumes so Z errors are included; it slows candidate generation. |
| Consensus channel | Helpful when several candidates are available; it can favour errors shared by all candidates. Train with and without it and compare. |
| Class channels | Turn on for multi-class (semantic) masks. Adds the label map and, per pixel, the share of the other candidates with a different label. Without it the model only sees foreground versus background and cannot tell a wrong class. |
| Ranking margin | Pairs whose true Dice differs by at most this value are ignored by the ranking loss. Real candidates often differ by 0.01 or less: use 0 when training on them. |
| Native crop / Windows at inference | 0 resizes the whole image to Input size. A value such as 512 cuts windows at the original resolution where candidates disagree, so 1-3 px boundary differences stay visible. At inference the given number of windows is scored and the logits are averaged. On the official SEM images, 4 windows of 512 px cover a median 97% of the pixels where candidates disagree. |
| Real candidate share | Needs a manifest column `candidates` (real candidate masks separated by `;`). The target is their actual Macro Dice against `mask` at full resolution. This share of training groups uses them (with random flips and rotations); validation uses them whenever present, so `best.pt` is chosen on real candidates. |
| Fine error types | `warp` (smooth 1-3 px boundary displacement), `relabel` (one region gets another existing class) and `speck` (tiny extra region of any ID up to the largest, possibly a class the reference lacks, or a small region removed). They model the small differences seen between real candidates. |

## Limitations

- Synthetic errors are not real model errors. Validate on real predictions before claiming accuracy, and report synthetic and real results separately. Measured example: a model trained only on synthetic errors from the official SEM references reached a synthetic validation Spearman of 0.95 and 0.91 on synthetic errors of held-out images, but 0.05 on the real candidates of the same held-out images (94 images, batches 4-7). Real candidates differ mostly by 1-3 px at boundaries (median 0.26% of pixels) and by small regions of a rare class, which coarse synthetic errors do not cover.
- Scores are predicted Dice on resized slices and are not calibrated across datasets. Compare candidates within one image.
- Volumes are scored slice-wise; 3D context beyond one slice is not used.
- Achieved Dice still leans towards the high band with mild modes even with balancing (measured on synthetic masks: about half of candidates at 0.9 or above).
- Errors are image-independent; the model may learn mask-shape cues. Compare against an image-free baseline (zero the image channel) to check.

## Installation

~~~sh
python -m pip install -r methods/learned/requirements.txt
# NVIDIA GPU (RTX 50xx needs CUDA 12.8+): install the CUDA build of PyTorch first
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
~~~

Tested locally with Python 3.11.9, torch 2.11.0+cu128 and torchvision 0.26.0 on an RTX 5070 Ti Laptop GPU.

## Tests

~~~sh
python -m unittest discover -s tests -p "test_learned*.py" -v
~~~

`tests/test_learned_training.py` covers pairing, manifests, group-wise splitting, resizing geometry, candidate scores equal to actual Dice, channel encoding, a short CPU training run, checkpoint installation, the pipeline returning `available=True` with trained weights, `available=False` without weights, stopping, and GUI construction. All on small synthetic data.
