# Experiment 2 | Can higher-resolution tiles detect local errors?

[Main program and installation](README.md) · [Tiling implementation](scale.py) · [Shift experiment](scale_shift.py) · [Data sources](../../references/DINOv2.md)

**Conclusion.** Tiling worked on one controlled misregistration case, but did not improve the overall ranking consistently. It can serve as supplementary evidence when checking boundary anomalies.

## Running and output

```bash
python -m methods.dinov2 --raw image.tif a.tif b.tif c.tif > scores.json
python -m methods.dinov2 --raw ct.tif --depth 16 a.tif b.tif c.tif > ct.json
```

Compare the rankings given by `scores.global` and `scores.tiles` for the same candidates. The two use different score scales. `features.tiles` gives the aggregated eight-feature evidence. The 2D `global_risk_grids` belongs to the whole-image entry; per-tile heatmaps are not exported at present.

## Tile design

| Input | Whole-image grid | Tiling | Total grid |
|---|---|---|---|
| SEM | 40×60 | 2×3 tiles, each 28×28 | 56×84 |
| UroCell | 60×60 | 2×2 tiles, each 40×40 | 80×80 |
| 3D slice groups | Longest side 20 | 2×2 tiles, each with longest side 20 | Longest side about 40 |

Grid units are tokens. Each tile is encoded independently, tiles do not overlap, and the last row and column are included. In 2D the foreground classes present in a tile are averaged, then weighted by effective pixel area. Volumes are also weighted by the group's actual number of slices. Constant images and regions without foreground/background contrast do not count towards a candidate's weight.

`support.tiles` records the effective fraction in 3D. The lowest fraction, 49%, occurs on CryoET042, so for some candidates only about half the volume supports the tile comparison. Tiling changes context, class composition and sampling density at the same time, so the effect cannot be attributed to resolution alone. Interpolation on UroCell does not create new physical detail either.

## Results

Each cell gives strict hits and the mean GT Dice of the selected candidate.

| Data | Samples | Whole image | Tiles |
|---|---:|---:|---:|
| Official SEM | 169 | 65 / 0.9630 | 59 / 0.9581 |
| Official CryoET | 5 | 0 / 0.8648 | 0 / 0.8668 |
| Official placenta CT | 2 | 1 / 0.8314 | 1 / 0.8314 |
| External spleen CT | 10 | 4 / 0.6377 | 4 / 0.5674 |
| External membrane CryoET | 1 | 1 / 0.0778 | 0 / 0.0609 |
| External UroCell | 48 slices | 32 / 0.8468 | 29 / 0.8421 |

## Separate misregistration diagnosis

On the same external membrane volume, GT is shifted along the X axis with zero padding beyond the edge; the unshifted answer is not provided.

| Shift | GT Dice | Methods that pick this candidate first |
|---:|---:|---|
| 1 voxel | 0.7794 | Tiles |
| 4 voxels | 0.4053 | Whole image, Mask-only, overlap control |
| 9 voxels | 0.1288 | None |

Tiling picked the least-shifted candidate. These three artificial candidates are used only to diagnose position sensitivity and do not count as an independent external test. Run `scale_shift` as described in the main appendix and look at `shift-detail.csv` and `shift-summary.csv`.
