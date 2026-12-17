# DINOv2 data and software register

Applies to the [main program](../methods/dinov2/README.md) and the
[mask-only](../methods/dinov2/MASK_ONLY.md), [tiling](../methods/dinov2/TILING.md)
and [fusion](../methods/dinov2/FUSION.md) experiments.
Use the linked snapshots for reproduction. Source datasets, fitted trees
and model weights are not bundled in the repository. Check each source's
terms before redistribution.

## Competition data

| Source | Use |
|---|---|
| [FIB-SEM on Zenodo](https://zenodo.org/records/24786597) | 169 images across seven batches. The offline preparation step excludes the proofread candidate. Three predictions remain per image. The previous supervised tree head used public SEM targets with held-batch evaluation. |
| [CryoET synaptic vesicles on Zenodo](https://zenodo.org/records/24830753) | Five labeled volumes, 515 planes and 40 candidates. |
| [Placenta synchrotron CT on Zenodo](https://zenodo.org/records/24831145) | Two labeled volumes, 1,024 planes and 20 candidates. |

The [regression manifest](../methods/dinov2/regression.json) pins raw files.
The 3D studies use full reference volumes for evaluation. The ranking code
receives no ground truth. The unsupervised rules did not fit official labels.

## External data actually evaluated

| Dataset and citation | Exact source | Split and role |
|---|---|---|
| Žerovnik Mekuč et al., UroCell (2020), [paper](https://doi.org/10.1016/j.compbiomed.2020.103693) | [GitHub snapshot 4bab22a](https://github.com/MancaZerovnikMekuc/UroCell/tree/4bab22add57dd00dacb7ecffae2205e6d1422299), CC BY-NC-SA 4.0 | Pair data with mito/binary by voxel index. Two of five sorted blocks supply generator fitting and threshold selection. The other three supply 16 sections each. The scale study reuses the same predictions. |
| Antonelli et al., [Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9), [Task09 Spleen](https://medicaldecathlon.com/) | [MedOtter mirror 6ba3d36](https://huggingface.co/datasets/MedOtter/msd-spleen/tree/6ba3d36fc2521cd079658f7787ccbb9f7d4185d7) | Public imagesTr and labelsTr. Generator training on 22, 24–27. Thresholds on 28–29. Evaluation on 10, 12–14, 16–21. These are internal splits of the public data. |
| Heebner et al., [Dryad data](https://doi.org/10.5061/dryad.rxwdbrvct), [JoVE paper](https://doi.org/10.3791/64435) | [Dragonfly CryoET mirror 519da4a](https://huggingface.co/datasets/kassab11/Dragonfly_CryoET_dataset/tree/519da4acae6fa7567c89d61dd5c19f3705a2ca50) | One tomogram, planes 001–239, annotation/Membrane. Three intensity-filter candidates. The separate 1, 4 and 9 voxel shift experiment uses this same reference. |

Candidate generators are implemented in [urocell.py](../methods/dinov2/urocell.py)
and [scale_external.py](../methods/dinov2/scale_external.py). No published
generator rankings were imported. [Lucchi EM](https://www.epfl.ch/labs/cvlab/data/data-em/)
remains outside these results.

## Model and algorithms

* Oquab et al., [DINOv2](https://arxiv.org/abs/2304.07193),
  [Meta repository](https://github.com/facebookresearch/dinov2).
  [facebook/dinov2-small at ed25f3a](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)
  supplies the frozen 384-dimensional ViT-S/14 features.
  [weights.py](../methods/dinov2/weights.py) lists the full revision and
  SHA-256 digests of config.json and model.safetensors.
* [Extra Trees](https://doi.org/10.1007/s10994-006-6226-1) fits the prior
  SEM ranking head. [Random forests](https://doi.org/10.1023/A:1010933404324),
  logistic regression and Gaussian naive Bayes generate external candidates.
  [Dice](https://doi.org/10.2307/1932409) measures reference overlap and
  provides the separate peer-consensus control.

## Software used

Versions record the run environment. Install the module's [runtime requirements](../methods/dinov2/requirements.txt)
and [optional extras](../methods/dinov2/requirements-extra.txt). Report and
development tools are optional for inference.

| Tool | Role |
|---|---|
| [Python 3.11.18](https://docs.python.org/3.11/), [uv 0.13.9](https://docs.astral.sh/uv/), [pip 26.3.1](https://pip.pypa.io/) | Environment and package installation |
| [PyTorch 2.8.0 CPU](https://pytorch.org/), [Transformers 4.57.6](https://huggingface.co/docs/transformers/v4.57.6/en/model_doc/dinov2), [Safetensors 0.8.0](https://huggingface.co/docs/safetensors/) | Offline model loading, token extraction and attention projections |
| [NumPy 2.4.6](https://numpy.org/), [SciPy 1.17.1](https://scipy.org/) | Grid operations, filters, sparse graphs, boundary comparisons and statistics |
| [scikit-learn 1.8.0](https://scikit-learn.org/1.8/) | Ranking models, candidate generation and threshold selection |
| [tifffile 2026.3.3](https://pypi.org/project/tifffile/), [imagecodecs 2026.3.6](https://pypi.org/project/imagecodecs/), [NiBabel 5.5.0](https://nipy.org/nibabel/) | TIFF decoding, NIfTI data and affine checks |
| [Git 2.56.1](https://git-scm.com/), [curl 8.14.1](https://curl.se/), [Requests 2.34.2](https://requests.readthedocs.io/), [Hugging Face Hub](https://huggingface.co/docs/hub/) | Repository access, dataset discovery and retrieval |
| [openpyxl 3.1.5](https://openpyxl.readthedocs.io/) | Excel results and per-slice charts |
| [pytest 9.2.0](https://docs.pytest.org/), [unittest](https://docs.python.org/3.11/library/unittest.html), [Ruff 0.17.7](https://docs.astral.sh/ruff/) | Tests, lint and formatting |
