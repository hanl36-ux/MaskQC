# Three independent branches
| Branch | Directory | Deliverable |
|---|---|---|
| feature/traditional | methods/traditional | Edge alignment, local contrast, texture, optional candidate agreement. Explain scores in details. |
| feature/dinov2 | methods/dinov2 | Frozen embeddings cached per image. Support CPU or report unavailable. Flag unresolved small regions. |
| feature/learned | methods/learned | External supervised training in train.py, perturbations in perturbation.py, inference in method.py. No imports from either baseline. |

Each owner adds tests/test_<folder>.py. Submit separate PRs. Team lead owns loader, pipeline, CLI, CI and integration.
External data lead checks license, pairing and source overlap. Split by source specimen before generating perturbations. Compute actual Dice against external references. Record class aggregation.
Research lead records citations and limitations. Evaluation lead keeps official answers separate until predictions freeze. Presentation lead prepares demo and summary from measured results.
