# Literature notes

Add one row per paper. Link the DOI or publisher page and explain one idea the team could test. Use the module names traditional, dinov2, learned, or evaluation. Notes may be in English or Chinese.

| Paper and year | DOI or link | Module | Data and method | What should we try? | Limitation |
|---|---|---|---|---|---|
| Archit et al., *Segment Anything for Microscopy* (2025) | [DOI](https://doi.org/10.1038/s41592-024-02580-4) | learned, evaluation | μSAM adapts Segment Anything for segmentation and tracking in multidimensional microscopy data. | Generate μSAM candidate masks on held-out external annotated images. Score them with MaskQC, then compare the ranking with Dice against reference masks. This tests whether training on synthetic perturbations transfers to real model errors. | μSAM generates masks. Its performance on our three datasets and the validity of the proposed quality-ranking experiment need separate evaluation. |
