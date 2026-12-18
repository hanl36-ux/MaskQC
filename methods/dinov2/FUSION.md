# Experiment 3 | Can a combined ranking beat a single method?

[Main program and installation](README.md) · [Fusion function](scale.py) · [Offline evaluation](scale_report.py) · [Data sources](../../references/DINOv2.md)

**Conclusion.** The benefit of the three equal-weight combinations depends on the dataset. On the official SEM data, the existing supervised tree model works best on its own. The fusion results are kept as an experimental control and the default pipeline is unchanged.

## Three combinations

| Output field | Inputs | Scope |
|---|---|---|
| fusion | Whole image + tiles | 2D and 3D data through the unified entry |
| forest_plus_tiles | Full SEM tree model + tiles | Offline evaluation on SEM and UroCell |
| forest_plus_mask | Full SEM tree model + Mask-only | Offline evaluation on SEM and UroCell |

Each branch first subtracts the mean and divides by the standard deviation across the candidates of one image, with a lower bound of 1e-7 on the denominator. The two standardised scores are averaged arithmetically and sorted in descending order. A branch that gives all candidates the same score contributes zero. If both branches prefer the same under-segmented candidate, the average can still choose wrongly.

```bash
python -m methods.dinov2 --raw image.tif a.tif b.tif c.tif > scores.json
```

Read the scores in `scores.fusion` in the order of `candidates`. For the supervised combinations, call `scale_report` as described in the main appendix and read `sem-summary.csv` or `uro-summary.csv`. SEM uses the original leave-batch-out scores; UroCell uses the tree model frozen on SEM. Neither retrains fusion weights. Fusion scores do not inherit the original model's 0.12 review threshold or its confidence calibration.

## Whole image and tile fusion

The table gives strict top-1 hits; the last column is the mean GT Dice of the fusion's choice.

| Data | Whole image | Tiles | Fusion | Mean Dice |
|---|---:|---:|---:|---:|
| Official SEM | 65/169 | 59/169 | 68/169 | 0.9621 |
| Official CryoET | 0/5 | 0/5 | 0/5 | 0.8648 |
| Official placenta CT | 1/2 | 1/2 | 1/2 | 0.8314 |
| External spleen CT | 4/10 | 4/10 | 2/10 | 0.5698 |
| External membrane CryoET | 1/1 | 0/1 | 1/1 | 0.0778 |
| External UroCell | 32/48 | 29/48 | 33/48 | 0.8484 |

On UroCell the whole-image rule picks the naive Bayes candidate on all 48 slices. Fusion changed only one choice. On the external membrane volume even the best candidate has Dice 0.0778, so the quality of candidate generation still needs checking.

## Supervised tree model fused with the new branches

| Method | SEM top-1 | SEM Dice | UroCell top-1 | UroCell Dice |
|---|---:|---:|---:|---:|
| Full tree model | 112/169 | 0.9741 | 24/48 | 0.8346 |
| Plus tiles | 98/169 | 0.9704 | 30/48 | 0.8421 |
| Plus Mask-only | 103/169 | 0.9640 | 26/48 | 0.8398 |

On SEM the two combinations lose 14 and 9 hits respectively. On UroCell they improve, but on the same 3 blocks that had already been examined. If weights are later learned per dataset, the combination rule should be fixed on an independent development set and a new external test set kept aside.
