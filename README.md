# MaskQC: ranking segmentation masks without ground truth

ML for Microscopy Hackathon 3, Challenge 1.8: *Segmentation Quality Assessment Without Ground Truth*.

You give MaskQC one microscopy image (2D, or a 3D volume) and several candidate segmentation masks for it. These can come from different models, settings or software. MaskQC ranks the candidates from best to worst, recommends one, shows where the candidates disagree, and flags samples that a person should review. At inference it uses no reference mask.

## Contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Model weights](#model-weights)
- [Results](#results)
- [Data use rules](#data-use-rules)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Attribution and disclosure](#attribution-and-disclosure)
- [Team](#team)
- [License](#license)

## How it works

Three independent methods score every candidate. All three use the same interface (`INTERFACE.md`): one call receives the image and all candidate masks, and returns one score per candidate plus an optional per-pixel "suspicion" heatmap. Scores are only compared within one image.

| Method | Idea | Needs |
|---|---|---|
| **learned** (`methods/learned`) | A ResNet18 sees the image together with one candidate, its boundary and the pixel-wise agreement of all candidates. It is trained to rank candidates by their true Dice against expert masks, using a regression loss plus a pairwise ranking loss. At inference it scores four 512 px windows where candidates disagree most, with 8-view test-time augmentation and a 3-seed ensemble. Separate models for 2D SEM and 3D volumes. A domain check sends inputs unlike its training data to a consensus fallback. | torch, weights from the Release |
| **traditional** (`methods/traditional`) | Hand-crafted image evidence measured only in the "disputed zone" where candidates differ: boundary gradient strength, inside/outside contrast, texture difference, fragmentation, and agreement with the other candidates. Weights were chosen on a development split. In 3D, agreement leads. | scipy |
| **dinov2** (`methods/dinov2`) | Frozen DINOv2 ViT-S/14 patch features. Measures whether a mask's boundaries and regions follow the image's visual features (edge alignment, foreground/background separation, coherence, graph cut and more). | transformers, DINOv2 weights (downloaded with a pinned SHA-256) |

**Combined recommendation** (`pipeline.combine`). Each method is used where it is strongest. We tested fusing the three methods, and on held-out data every fused rule was worse than the learned method alone (see [Combining the methods](#combining-the-methods)). So a fixed priority decides: **learned → traditional → dinov2**. The first method that scored the sample with its own model (not a fallback) gives the ranking:

- On image types the learned models were trained on (SEM, cryo-ET, placenta CT), the learned method recommends.
- On other image types (for example fluorescence GUV images), the learned method falls back and the training-free methods take over.
- The report always shows all three rankings side by side.

The learned method also reports a **ranking confidence** (high, medium or low): how clearly its first choice beats its second. This is a margin between the top two, not an estimate of mask quality. A sample is flagged for review when:

- the recommending method had to use a fallback, or
- its ranking confidence is low, or
- the recommending method has no calibrated confidence and most of the other methods put a different candidate first.

## Quick start

Use Python 3.11 in a fresh virtual environment, from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pip install -r methods/traditional/requirements.txt
python -m pip install -r methods/learned/requirements.txt     # installs torch (CPU works; see the file for CUDA)
python -m pip install -r methods/dinov2/requirements.txt
python -m methods.dinov2.weights                               # one-time download of DINOv2 weights (about 90 MB)
```

Download the learned weights as described in [Model weights](#model-weights). Every method that is missing its packages or weights reports `available=False` with a reason; the others still run.

```sh
python -m unittest discover -s tests -v       # all tests
python main.py                                # built-in synthetic 2D example
python main.py --volume                       # built-in synthetic 3D example
```

**Desktop app.** Run `python app.py`; on Windows you can double-click `MaskQC.cmd` instead. You can either choose a dataset folder, or choose one image and its candidate masks (TIFF, PNG or NPY). Then press **Run MaskQC**. The app lists the recommendation for every sample, with confidence and review reasons, saves `results.csv` and opens the HTML report.

**Command line.** Put each sample's image in `image/` and its candidate masks in `segmentations/` (the official challenge layout), then:

```sh
python main.py --root PATH_TO_DATA --list
python main.py --root PATH_TO_DATA --sample img_0126
python main.py --root PATH_TO_DATA --all --csv results.csv --report report.html
```

- `results.csv`: every candidate's score and rank from each method, plus the recommendation and review flag.
- `report.html`: one offline page. It has an overview table, overlays of the key candidates, a map of where candidates disagree and the per-method score table.

Learned method options (environment variables):

| Variable | Values | Effect |
|---|---|---|
| `MASKQC_LEARNED_MODE` | `machine` (default), `with_proofread` | Use `with_proofread` when one of the candidates is a human-proofread mask. |
| `MASKQC_LEARNED_TTA` | `1` (default), `0` | Test-time augmentation. |
| `MASKQC_LEARNED_WEIGHTS` | path | Use other weights instead of `methods/learned/weights`. |

Training your own learned model is described in `methods/learned/TRAINING.md`.

## Model weights

Weights are not stored in git. Download `maskqc_learned_weights.zip` from the [Releases page](https://github.com/hanl36-ux/MaskQC/releases) and unzip it into `methods/learned/weights/`:

```
methods/learned/weights/
  1_sem/            seed42.pt seed7.pt seed123.pt confidence.json   2D SEM ensemble
  2_volume/         model.pt                                        3D model (cryo-ET, placenta CT)
  with_proofread/   1_sem/ 2_volume/                                models for MASKQC_LEARNED_MODE=with_proofread
```

`SHA256SUMS.txt` in the archive lists the checksums. The model folder is chosen automatically: each folder stores a profile of its training data, and the first folder whose profile matches the input is used.

**Default weights and evaluated weights.** After evaluation we retrained the SEM ensemble with the same recipe on all 169 official SEM images (batches 01–07). These are the default `1_sem` weights, so no held-out SEM image is left to score them. The SEM numbers under Results come from the evaluated ensemble trained on batches 01–05. To reproduce them, download `maskqc_learned_weights_evaluated_sem.zip` from the same Release and replace `methods/learned/weights/1_sem/` with its `1_sem/` folder. Label-free checks of the default ensemble on batches 06–07 (machine candidates only): it picks the same candidate as the evaluated ensemble on 40 of 44 images (mean within-image rank correlation 0.93). GUV fluorescence images still fall back to consensus, and cryo-ET and placenta CT still use the 3D model. The 3D model is likewise trained on all 7 annotated volumes. The confidence thresholds are the label-free ones computed for the evaluated ensemble.

## Results

All numbers are on images that were never used for training or model selection. Each method was evaluated under its own protocol, listed in the table, so compare rows with care.

Metrics:
- **Top-1**: share of samples where the recommended candidate is the true best (highest Dice against the expert mask).
- **Spearman**: rank correlation between the predicted ranking and the true ranking within each sample, averaged over samples.
- **Regret**: Dice of the best candidate minus Dice of the recommended one. Lower is better.

### SEM, machine candidates only (main task)

Each image has 3 machine-generated candidates; the human-proofread mask serves only as the reference.

| Method | Protocol | Top-1 | Spearman | Regret |
|---|---|---|---|---|
| **learned** (evaluated model) | trained on batches 01–05, tested on batches 06–07 (44 images) | **70.5%** (31/44) | **0.784** | **0.0078** |
| learned (first frozen model) | trained on batches 01–03, selected on 04–05, tested on 06–07 | 65.9% (29/44) | 0.705 | 0.0081 |
| consensus baseline (mean Dice with the other candidates) | same 44 images | 61.4% | 0.682 | 0.0324 |
| random pick | same 44 images | 33.3% | 0 | 0.0335 |
| dinov2 (supervised ranker) | leave-one-batch-out over all 7 batches (169 images) | 66.3% (112/169) | – | mean selected Dice 0.974 |

How we selected the evaluated learned model: we first froze the model chosen on the development split and evaluated it once on batches 06–07 (second row). Before seeing any further results, we registered one rule: retrain the same recipe on batches 01–05 and keep whichever does better on 06–07. The retrained model did better (first row). Batches 06–07 were therefore used twice, and the first-row numbers carry that caveat. The default download is this recipe retrained on all seven batches (see Model weights).

Ranking confidence of the evaluated model on the same 44 images (thresholds are the thirds of the margin distribution, computed without labels):

| Confidence | Images | Top-1 | Regret |
|---|---|---|---|
| high | 15 | 93% | 0.0005 |
| medium | 14 | 64% | 0.0216 |
| low | 15 | 53% | 0.0021 |

In practice: the low-confidence third of the images is flagged for review. On the other two thirds, the recommended mask was the true best 79% of the time (23/29); on the flagged third, 53% (8/15).

Many SEM candidates are almost identical: on 59% of test images the best two candidates differ by less than 0.005 Dice. Low-confidence picks are therefore usually cheap mistakes.

### Combining the methods

Can the three methods together beat the best one? We wrote down the protocol and the decision rule before computing any fused score. The test data was SEM batches 04–07 (94 images, machine candidates only); all three inputs are clean there:

- learned: the version trained on batches 01–03;
- traditional: weights chosen on batches 01–03;
- dinov2: the training-free scorer.

For fusion, each method's scores were z-scored within each image.

| Rule | Top-1 | Spearman | Regret |
|---|---|---|---|
| **learned alone** | **64.9%** | **0.739** | **0.0048** |
| weighted mean, weights by leave-one-batch-out (chosen weights: learned 0.9, dinov2 0.1, traditional 0) | 63.8% | 0.734 | 0.0048 |
| rank mean (Borda vote) | 49.3% | 0.502 | 0.0081 |
| equal-weight mean | 47.9% | 0.484 | 0.0124 |
| use the pick of traditional and dinov2 when they agree, else learned | 57.4% | – | 0.0076 |
| dinov2 alone | 42.6% | 0.309 | 0.0126 |
| traditional alone | 31.9% | 0.085 | 0.0278 |

No fused rule passed the pre-registered criterion, so the learned method stays the recommender on SEM. The disagreement of the other two methods also does not signal errors here. On the 31 images where both disagreed with the learned pick, that pick was right 71% of the time, above its 65% overall. This is why the review flag uses the learned confidence instead.

The training-free methods are weak on SEM machine candidates, whose differences are subtle (typically a few boundary pixels). They remain useful in two ways:

- They score image types the learned models have never seen.
- traditional reaches 59.6% (random 25%) when a human-proofread mask is among the candidates.

### SEM with the human-proofread mask among the candidates

| Method | Protocol | Top-1 (finds the proofread mask) |
|---|---|---|
| learned, `with_proofread` mode | trained on batches 01–03, tested on 06–07 (44 images) | 86.4% (Spearman 0.818) |
| traditional | weights chosen on batches 01–03, tested on 04–07 (94 images) | 59.6% (random 25%) |

### 3D volumes (cryo-ET and placenta CT, 7 annotated volumes)

| Method | Protocol | Top-1 | Spearman | Regret |
|---|---|---|---|---|
| learned | leave-one-volume-out (7 folds) | 43% (3/7) | 0.877 | 0.005 |
| consensus baseline | same | 29% (2/7) | 0.801 | 0.015 |
| traditional (agreement-led) | placenta CT, weights fixed on cryo-ET | – | – | 0.033 (random 0.054) |
| dinov2 (rule-based) | 5 cryo-ET + 2 placenta, no training | 1/7 | – | cryo-ET 0.022, placenta 0.093 |

In every learned miss, the pick was the true second-best candidate. The delivered 3D model is retrained on all 7 volumes, so no held-out 3D volume is left for it; the numbers above come from the leave-one-out models.

Details and reproduction scripts: `methods/learned/TRAINING.md`, `methods/traditional/experiments/README.md`, `methods/dinov2/README.md`.

## Data use rules

- Official expert masks (identified through `key.csv` or `sample_groundtruth`) are used as training targets on a declared training split only.
- Results are reported only on images or volumes never used for training or model selection.
- At inference no method reads `key.csv`, ground truth, file names, candidate IDs or the identity of the model that produced a candidate.
- We did not train on the public source datasets of the official data, because they may contain the held-out images.
- The delivered learned models are trained on official challenge data only. External data used in DINOv2 experiments is listed with sources in `references/DINOv2.md`.

## Limitations

- **Shared errors.** If several candidates make the same mistake, agreement-based evidence, including consensus and the learned agreement channel, can prefer the wrong mask. Example: on test image `img_0162` two candidates share an error (Dice 0.742 and 0.725) and the best candidate (0.968) is the outlier. The learned model and consensus both pick a wrong candidate, with medium confidence.
- **Confidence is about the ranking, not quality.** Two candidates can both be bad and still be ranked clearly. Ranking confidence says how sure the model is about the order, not whether the top mask is good.
- **Domain.** The learned models were trained on the challenge's SEM images and on cryo-ET and placenta CT volumes. Other image types (for example the GUV fluorescence samples) fall back to consensus and are flagged for review.
- **Small 3D evaluation.** Only 7 annotated volumes exist, so the 3D numbers are uncertain.
- **Experimental quality model.** We also trained an absolute-quality model on synthetic errors added to every candidate. It detects error types it was trained on, but not unseen ones. It is not part of the delivered pipeline.

## Repository layout

```
app.py, MaskQC.cmd                         desktop app (choose data, run, open the report)
main.py, pipeline.py, loader.py, report.py   command line, method runner, data loader, HTML report
methods/learned/       learned quality model: training, inference, domain check, GUIs
methods/traditional/   hand-crafted image features and weight-selection experiments
methods/dinov2/        DINOv2 feature scorer and research scripts
tests/                 shared tests (root requirements) and per-method tests (tests/test_<method>*.py)
references/            literature notes and data sources
INTERFACE.md           method API
```

Continuous integration runs the shared tests on Windows and Linux, one job per method with only that method's requirements, and one integration job with everything installed.

## Attribution and disclosure

**Data.** The Challenge 1.8 datasets were provided by the ML for Microscopy Hackathon 3 organisers:

- Berger, C. and Darrow, M. (2026). *Machine Learning for Microscopy Hackathon 3 dataset: Evaluating performance of machine-learning based cryo-FIB lamella segmentation*. Zenodo. [doi:10.5281/zenodo.24786597](https://doi.org/10.5281/zenodo.24786597) (CC BY 4.0).
- Glynn, C., Csondor, R., Smith, J., Pennington, A., Grange, M., Case, M., Katsini, A. and Adebo, D. (2025). *Test segmentations of Synaptic Vesicles from Cryo-ET Images of Mouse Hippocampal Tissue*. Zenodo. [doi:10.5281/zenodo.24830753](https://doi.org/10.5281/zenodo.24830753) (CC0 1.0).
- Adebo, D., Kersley, S., Pennington, A. and Darrow, M. (2026). *Syncrotron-CT crops of Human Placental Tissue Segmentation Dataset*. Zenodo. [doi:10.5281/zenodo.24831145](https://doi.org/10.5281/zenodo.24831145) (CC0 1.0).

**Pretrained models.**

- The learned ranker starts from the torchvision ResNet18 ImageNet-1k weights (`ResNet18_Weights.DEFAULT`, BSD-3-Clause).
- The DINOv2 method uses `facebook/dinov2-small` (Apache-2.0; Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023), downloaded at a pinned revision with SHA-256 checks.

**Software.** PyTorch, torchvision, Hugging Face Transformers and safetensors, NumPy, SciPy, tifffile, Pillow.

**External data, used in experiments only.** These sets did not enter the delivered models:

- S. pombe cryo-ET membranes, from the CryoET Data Portal datasets 10000/10001 (CC BY 4.0; doi:10.1101/2022.04.12.488077, doi:10.1038/s41592-022-01746-2);
- High-Chromium Cast Iron SEM Microstructure Dataset ([Zenodo 21931379](https://zenodo.org/records/21931379));
- MiNa micro- and nanoplastic SEM dataset ([Zenodo 23627019](https://zenodo.org/records/23627019)).

The DINOv2 validation data and literature are listed in `references/`.

**Work before the event.** The repository was created on 14 December 2026 with only a `.gitignore` and a one-line README. All code, models and results were produced during the hackathon (15–17 December 2026).

## Team

| Member | Affiliation |
|---|---|
| Han Li | University of Washington, Department of Chemistry |
| Marcus Wu | University of California, Berkeley, College of Letters and Science |
| Zechen Rui | University of Washington, Department of Chemistry |
| Selina He | University of Washington, College of Arts and Sciences |
| Tiantian Yu | University of Washington, College of Arts and Sciences |
| Minghao Ye | University of Washington, College of Engineering |
| Chloe Chen | University of Washington, College of Arts and Sciences |

## Data

The challenge data is provided by the organisers. Our working copy:
[Google Drive](https://drive.google.com/drive/folders/1_EDtu3yasWwjPR0uQ1qsXVBz38nDs83L?usp=drive_link)

## License

Code: [MIT License](LICENSE). Released model weights: same terms. They were fine-tuned from torchvision ResNet18 ImageNet weights (BSD-3-Clause). The DINOv2 method downloads `facebook/dinov2-small` under its own Apache-2.0 license. The datasets keep their own licenses (see Attribution and disclosure).
