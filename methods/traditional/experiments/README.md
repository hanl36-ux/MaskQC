# Method 1 (traditional features): experiments and how to reproduce them

These scripts produce every number reported for method 1. They read official
answer files (`key.csv`, `sample_groundtruth`) **only after** all scores have been
computed and written to disk; nothing from those files feeds back into
`method.py`. No data, results or figures are committed.

Run everything from the repository root with the root requirements plus
`methods/traditional/requirements.txt` installed.

## Data split (SEM)

- 169 SEM images, 4 candidates each (3 model predictions + 1 proofread mask).
- **Dev**: batches 01-03, 75 images. Used for every design choice: texture
  windows, band width, disputed-zone radius, feature weights.
- **Test**: batches 04-07, 94 images. Held out; no parameter was tuned on it.
  It has been looked at three times: 59.6% for a first version of the features,
  60.6% for the final features with an earlier weight set
  (0.08/0.09/0.65/0.06/0.12), and 59.6% with the current weights. The earlier
  weight set could not be reproduced from the procedure below, so `method.py`
  now uses exactly what `select_weights.py` outputs, and we report 59.6%.
- This is an internal split of the public 169 images, not the organisers'
  held-back test set.

## Weight selection

`select_weights.py`: every weighting of the five features on a 0.1 grid that
sums to 1 is scored on dev. The weights in `method.py` are the mean of all
weightings within 2 points of the best dev top-1 (13 weightings), rounded to 3
decimals: boundary 0.069, contrast 0.092, texture 0.646, agreement 0.054,
fragmentation 0.138. Texture parameters
were chosen beforehand with `sweep_texture.py` (dev only).

3D volumes use `WEIGHTS_3D` (agreement 0.95, boundary 0.05 as a tie-break).
This was decided after looking at the 5 annotated cryoET volumes, where the SEM
weights did worse than a random pick. There is no separate cryoET test set.
sCT was evaluated afterwards with these weights unchanged.

## Metrics

**Top-1 accuracy (SEM)**: fraction of images where the proofread candidate gets
the highest score. Reported two ways:

- *strict*: proofread is the unique highest score;
- *fractional*: if k candidates tie for the highest score and proofread is one
  of them, the image counts 1/k (the expected accuracy of breaking the tie at
  random). This is what "Ties split credit equally" on the figure means.

The combined score has **no ties** on SEM, so both definitions give the same
number for method 1, and it matches the ranking returned by `pipeline.py`
(which breaks ties by input order). Ties matter only for single features,
mainly fragmentation, which is a small integer count.

**Random baseline (SEM)**: 1 / 4 = 25%.

**Dice gap (3D)**: for each annotated volume, Dice of the selected (highest
scored) candidate against the ground truth, subtracted from the best Dice among
all candidates. Lower is better; 0 means the best candidate was picked. Dice is
computed on foreground (mask > 0); the candidates are binary.

**Random baseline (3D)**: best Dice minus the mean Dice over all candidates,
i.e. the expected gap of a uniformly random pick.

## Results

SEM, test split (94 images):

| scoring | fractional | strict | images with a tie at the top |
|---|---|---|---|
| **combined (method 1)** | **59.6%** | **56/94 = 59.6%** | 0 |
| texture only | 60.6% | 56/94 = 59.6% | 4 |
| fragmentation only | 33.9% | 16/94 = 17.0% | 59 |
| agreement only | 30.9% | 29/94 = 30.9% | 0 |
| contrast only | 27.7% | 26/94 = 27.7% | 0 |
| boundary only | 26.6% | 25/94 = 26.6% | 0 |
| random | 25% | | |

Dev split (75 images): combined 76.0% (57/75, no ties).
With 94 images the 95% interval is roughly ±10 points. On test, the combined
score picks the proofread mask in as many images as texture alone (56/94): the
other features help on dev but not measurably on test.

3D, mean Dice gap to the best candidate (whole volumes, no preview slab):

| data | annotated volumes | method 1 (`WEIGHTS_3D`) | random pick | SEM weights |
|---|---|---|---|---|
| cryoET | 5 (8 candidates) | **0.007** | 0.044 | 0.054 |
| sCT | 2 (10 candidates) | **0.033** | 0.054 | not run |

Spearman correlation between score and Dice per volume: cryoET +0.67 to +0.90,
sCT +0.89 and +0.59. Best candidate picked in 1/5 cryoET and 0/2 sCT volumes.

## Commands

```bash
# SEM: score all images (saved first), then compare with key.csv over all 169
python methods/traditional/experiments/eval_sem.py \
    --root <sem data dir> --key <key.csv> --out sem_results.json

# SEM: dev/test split, weight grid, strict and fractional top-1 per feature
python methods/traditional/experiments/select_weights.py \
    sem_results.json <key.csv> <data.csv>

# SEM: texture parameter sweep on dev only
python methods/traditional/experiments/sweep_texture.py <sem data dir> <key.csv>

# 3D: score annotated volumes (saved first), then Dice gap vs sample_groundtruth
python methods/traditional/experiments/eval_volumes.py \
    --root <cryoET or sCT dir> --out volumes.json --only-gt
```

`<sem data dir>` is the folder containing `data.csv`; `<data.csv>` is used only
to read each image's batch for the split. Scoring 169 SEM images takes a few
minutes; each 512³ sCT volume takes about a minute and 4.5 GB of memory.
