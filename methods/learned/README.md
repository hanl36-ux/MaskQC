# Mask perturbation tool

## Purpose

The tool generates candidate segmentations by modifying a reference mask. Each candidate retains the original label IDs. It computes similarity to the supplied reference, so an unreviewed Cellpose prediction remains a provisional reference. This tool generates training examples. It does not predict segmentation quality on unseen images.

It is an internal tool of the Learned module. Other methods must not import it (see AGENTS.md).

## Files

| File | Role |
|---|---|
| perturbation.py | The five operations (`perturb`), Macro Dice (`dice`), mask reading (`read_mask`) and the fixed-grid command line generator (`generate`). |
| random_masks.py | Randomised generation with target Dice bands, de-duplication, diff images and scores.csv (`create`). |
| local_errors.py | Local mix: separate errors on separate connected components (`components`, `apply_local`). |
| mask_io.py | Readers for TIFF, PNG, BMP, NPY, NPZ, Cellpose `_seg.npy`, NIfTI, NRRD, HDF5 and MAT. |
| mask_picker.py, Run.cmd | Tk graphical interface. Run.cmd is a Windows launcher. |
| dataset.py, train.py, train_gui.py, TrainRun.cmd, method.py | Quality model training and inference. See [TRAINING.md](TRAINING.md). |
| predict_gui.py, PredictRun.cmd | Score and rank candidate masks with a trained model; batch CSV export. |
| RunTests.cmd | Windows launcher for tests/test_learned*.py. |

## Installation

Use Python 3.11. From the repository root:

~~~sh
python -m pip install -r methods/learned/requirements.txt        # required: numpy, tifffile, scipy, Pillow
python -m pip install -r methods/learned/requirements-extra.txt  # optional: NIfTI, NRRD, HDF5 readers, imagecodecs
~~~

requirements.txt includes the root requirements. The optional readers are imported only when a file of that format is opened; the official competition TIFFs read without them. The graphical interface also needs Tk. It ships with the python.org installers for Windows and macOS; on Linux install it with the system package manager, for example `sudo apt install python3-tk`.

## Run

### Graphical interface

On Windows double-click Run.cmd. It looks for `.venv` in the folder that contains the repository, then in `%USERPROFILE%\Desktop\Hackathon\.venv`, and otherwise uses `python` from PATH. On any system you can run, from the repository root:

~~~sh
python -m methods.learned.mask_picker
~~~

Choose a label map or folder, select a destination, adjust settings, and inspect the preview. Use only trusted Cellpose projects. Background must be 0. Supply discrete 2D or 3D masks. When generation finishes, the output folder opens in Explorer, Finder or the Linux file manager (via xdg-open); if that fails the path is still shown in the summary dialog.

### Command line (fixed grid)

~~~sh
python -m methods.learned.perturbation SOURCE OUTPUT [--radii 1 3] [--ops dilate erode shift boundary drop] [--seed 42]
~~~

SOURCE is one mask file or a flat folder of masks. OUTPUT must not exist yet. Every operation is applied at every radius with the same seed, giving files named `<source>__<op>_<radius>.tif` plus scores.csv with the columns source, candidate, operation, radius, seed, macro_dice, dice_by_id, changed_pixels and empty. Randomised generation and target bands are available through the interface or the Python API below.

### Python API

Run from the repository root so that `methods` is importable.

~~~python
from methods.learned.perturbation import read_mask, perturb, dice
from methods.learned.random_masks import create, MODES
from methods.learned.local_errors import components, apply_local

mask = read_mask("label.tif")                       # int YX or ZYX, background 0
eroded = perturb(mask, "erode", radius=1, seed=0)   # returns a new array; input is not modified
score, per_id = dice(mask, eroded)                  # Macro Dice and {label: Dice}

# Writes variants/masks/*.tif, variants/diff/*.png and variants/scores.csv.
# mode is an index into MODES: 0 balanced bands, 1 any score, 2-5 one band.
saved, hits, seed = create(mask, "label.tif", "variants", count=20,
                           low=1, high=4, max_drop=1, seed=42, mode=0)

# Local mix in memory: at most one change per operation, each on a different component.
items = components(mask)
mixed, changes = apply_local(mask, items, ["erode", "dilate", "drop"], 1, 2, seed=7)
~~~

Operation names are `dilate`, `erode`, `shift`, `boundary` and `drop`. `radius` is a positive integer: grid steps for the geometric operations and the number of components for `drop`.

## Controls

| Setting | Behavior |
|---|---|
| Variants per mask | Requested number of distinct outputs per input. |
| Minimum and maximum strength | Inclusive range sampled separately for each operation. Translation uses pixels or voxels. Other geometric operations use iterations. Physical spacing is ignored. |
| Maximum components to remove | Global removal draws a count from 1 to this limit, subject to availability. Local mix can remove at most one component. |
| Random seed | Leave blank for a fresh seed. Reuse the recorded seed with the same input, settings and software versions to replay a run. |
| Target Macro Dice | Balanced cycles through [0.90,1), [0.75,0.90), [0.50,0.75), [0,0.50). Choose one band to target it or Any score to bypass targeting. |
| Dilation | Expand labels into background along grid axes. |
| Erosion | Remove boundary pixels or voxels near background or other labels. |
| Translation | Shift along one randomly selected axis and direction. |
| Boundary jitter | Copy neighboring labels in randomly selected blocks to deform outlines. |
| Object removal | Delete a connected component of a selected nonzero label. |
| Allow two global operations | With at least two choices, each global trial has a 50% chance to combine two distinct operations. |
| Local mix | Overrides global pairing. Applies each feasible selected error to a separate connected component, at most once per type. Requires at least two effective changes on distinct components. |

## Reading the results

The masks folder contains integer TIFFs. In diff, white indicates unchanged foreground, red removed pixels, green added pixels, yellow changed IDs and black unchanged background. A volume preview shows the most changed slice. Scores cover the entire volume.

For each nonzero ID present in either mask, Dice equals twice the intersection divided by the sum of both areas or volumes. Macro Dice averages these scores equally. A missing ID scores zero. This assumes corresponding IDs and does not match independently numbered objects.

Each slot allows 12 trials. Empty, duplicate and unchanged results are skipped. A missed target retains the nearest valid result and sets in_target to False in scores.csv. A slot without a valid result is skipped. Check actual scores before sampling for training. Keep related variants in the same specimen split.

## Strength depends on the dataset

One grid step means very different damage on different data, so do not reuse a single strength range everywhere. The table shows the mean Macro Dice over three seeds after one and three steps, measured on one candidate mask per competition dataset (3D values use 16 central slices). It only illustrates scale; it is not a calibration. Choose final ranges on the training data, not on official competition files.

| Data (structure half-thickness) | dilate | erode | shift | boundary | drop |
|---|---|---|---|---|---|
| FIB-SEM 2D, semantic 0-4 (small class 5-30 px, large classes 100-250 px) | 0.995 / 0.985 | 0.959 / 0.853 | 0.980 / 0.942 | 0.984 / 0.975 | 0.815 / 0.335 |
| Cryo-ET 3D vesicles, binary (1-3 px) | 0.719 / 0.419 | 0.239 / 0.000 | 0.786 / 0.456 | 0.830 / 0.708 | 0.998 / 0.977 |
| Placenta CT 3D, binary (5-7 px) | 0.964 / 0.900 | 0.857 / 0.539 | 0.967 / 0.902 | 0.981 / 0.968 | 1.000 / 0.986 |

Practical consequences, to be confirmed on the training data:

- Thin structures (Cryo-ET): a single erosion step can remove most of the mask, so the high-quality band cannot be reached with erosion. Prefer boundary jitter, local mix and removal of individual objects; with hundreds of vesicles, removing one changes Dice by about 0.01, so `max_drop` can be much larger than for other data.
- Semantic masks with few components per class (FIB-SEM): `drop` can delete an entire class and collapse Macro Dice. Keep `max_drop` at 1 or exclude `drop` for such data. Large classes need more steps before geometric errors become visible.
- Use the target Dice bands as the main control and give each dataset its own strength range so that every band is reachable. The lowest band may stay out of reach when many IDs or components remain untouched.
- Use the measured `macro_dice`, not the requested strength, as the quality label.

## 3D data and voxel spacing

All operations treat Z like Y and X: erosion uses a 3x3x3 neighbourhood, dilation and boundary jitter also act along Z, and translation picks Z for one third of shifts. Physical spacing is ignored, and the competition TIFFs carry no voxel size (resolution 1/1, no unit). If Z spacing differs from XY, one step along Z represents a different distance. Cryo-ET tomograms are also elongated along Z by the missing wedge even when voxels are isotropic, and some volumes have only 25 slices, so Z shifts remove a large fraction of a thin volume. Confirm the voxel size from the data source before choosing 3D strengths.

## Training data rules

- Perturb only references whose quality you trust. Scores are similarity to the supplied reference, not to the truth.
- Split references by source specimen into training, validation and test sets before generating perturbations, and keep every variant of a reference in the same split.
- Official ground truth may be used for training on a declared training split only; report results only on held-out data. Never use key.csv, ground truth, file names or candidate IDs as inputs or quality signals at inference.
- scores.csv records the seed and every applied step. Note the remaining settings (strength range, target mode, operations, local mix) and package versions yourself so that a set can be regenerated.
- Inspect the distribution of `macro_dice` and `in_target` before sampling; skipped or missed slots make the set smaller than requested.

## Tests

~~~sh
python -m unittest discover -s tests -p "test_learned*.py" -v
~~~

test_learned_perturbation.py checks reproducibility, label preservation, Dice and the command line generator. test_learned_generation.py checks that each operation has its intended effect, target bands, de-duplication, seed reproducibility, local mix and invalid settings. Both use small synthetic masks only.

## Reproducibility check

A 512 by 512 GUV reference with 17 IDs was tested using seed 42, four variants, strengths 1 to 12, balanced targets, all five operations and local mix. Macro Dice values were 0.918, 0.892, 0.846 and 0.851. Two of four met their targets. Each changed five objects, leaving twelve intact. The unchanged IDs alone contribute 12/17 to the mean, so the lowest target is unreachable in this example. Repeating the run reproduced the score table. These measurements describe controlled perturbations. Any improvement in model ranking accuracy requires independent validation. The GUV reference is not part of this repository, so this run cannot be repeated from the repository alone.

## Adaptive strength and within-object errors

Select Adaptive strength to interpret both strength fields as percentages (1 to 50). For a fixed 12 percent, enter 12 in both fields. The grid distance to background estimates the object radius. Surface edits use the largest interior depth near the chosen point. Values round to at least one pixel or voxel. Thickness is approximate and uses grid units. For adaptive whole-object erosion, a local radius cap and ridge protection help retain thin structures. A one-pixel target may yield no erosion.

Select Within-object mix to edit disjoint sites on one connected component. This takes precedence over Local mix. Object removal makes a local notch. The optional hole operation leaves a foreground rim. The cut operation can exceed the requested strength to span a thin branch and requires an increase in connected components at the time of the cut. Each candidate needs two successful edits. Small objects may lack suitable sites. Use Any score for a first preview.

Adaptive whole-mask mode samples one operation, scales it separately per component and disables global pairing. The CSV local_changes field records the effective radii and affected pixels. Within-object entries include the center in YX or ZYX order. These edits approximate segmentation failures. Their realism requires evaluation on external data.
