# Experiment 1 | Can the masks alone pick the best segmentation?

[Main program and installation](README.md) · [Implementation](scale.py) · [Overlap control](mask_control.py) · [Data sources](../../references/DINOv2.md)

**Conclusion.** Without the raw image, agreement between candidates can help screening. On the 7 official 3D volumes, DINOv2 and directly computed candidate overlap make the same first choice every time. We have not yet seen an extra benefit of deep consensus on this data.

## Running and output

```bash
python -m methods.dinov2 a.tif b.tif c.tif > mask.json
python -m methods.dinov2 --depth 16 a.tif b.tif c.tif > ct-mask.json
```

Input registered, same-size, non-negative integer TIFFs, excluding GT. The program does not read the raw image. `candidates` keeps the input order, and a higher `scores.mask` means closer to the other candidates. `leaders` returns the zero-based indices of all top-scoring candidates. With only two candidates the similarity is symmetric, so they always tie.

## Scoring

1. In 2D, the foreground indicator map times 0.6 is added to the label-change indicator map in a 5×5 neighbourhood times 0.4. Internal boundaries are kept, and renumbering non-zero labels does not change the result. The longest side is 36 tokens.
2. In 3D, non-zero labels are merged and the foreground fraction of each group of slices is computed: 8 slices per group for CryoET, 16 for CT, with a longest side of 20 tokens. Groups are weighted by their actual number of slices.
3. At DINOv2 layers 1, 6 and 12, the cosine similarity of features at corresponding positions is computed and averaged first over spatial positions, then over the other candidates. Each of the three layers is standardised across candidates, then they are averaged with equal weight.
4. The post-hoc control directly computes each candidate's mean Dice with the remaining masks; in 2D it averages over the foreground classes present in both. Neither method accesses GT during ranking.

## Results

Each cell gives strict hits and the mean GT Dice of the selected candidate. Ties share credit.

| Data | Samples | Mask-only | Overlap control |
|---|---:|---:|---:|
| Official SEM | 169 | 76 / 0.9492 | 93 / 0.9512 |
| Official CryoET | 5 | 2 / 0.8789 | 2 / 0.8789 |
| Official placenta CT | 2 | 0 / 0.8906 | 0 / 0.8906 |
| External spleen CT | 10 | 4 / 0.5872 | 6 / 0.6132 |
| External membrane CryoET | 1 | 0 / 0.0609 | 0.5 / 0.0693 |
| External UroCell | 48 slices | 25 / 0.8461 | 21 / 0.8435 |

## How to read this

In WL011, candidates 035 and 073, and in WL019, candidates 017 and 030, have identical binary foregrounds. The experiment keeps the official slots, so duplicated candidates add weight to the same opinion. If several models miss the same region, consensus can still be high. In such cases look at the raw image or an independent prediction; a consensus score must not be read as a probability of being correct.

For batch reproduction follow the main appendix and compare the mask rows of each group's `*-summary.csv` with the per-case results in `*-overlap.csv`.
