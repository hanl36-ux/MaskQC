Read INTERFACE.md, TASKS.md, START_HERE.md and IMPLEMENTATION.md before editing. Treat IMPLEMENTATION.md as recommended scientific starting points and document justified alternatives.
Only edit your assigned method directory and tests/test_<method>*.py. Integration owner manages shared files.
Use Python 3.11 compatible code. No cross-method imports. Lazy-load optional packages and document them in your own requirements.txt.
Dependencies are managed per module. The root requirements.txt holds only what loader, pipeline and main need; do not add method packages to it.
methods/<method>/requirements.txt lists what the method needs to run and pass its tests. Put format readers, GUIs and other extras in methods/<method>/requirements-extra.txt. Do not narrow the root version ranges of shared packages such as numpy.
Name method tests tests/test_<method>*.py, for example tests/test_learned_perturbation.py. CI runs them on a fresh machine with the root and your module requirements only. Tests without a method prefix are shared tests and must pass with the root requirements alone.
Official ground-truth masks (identified through key.csv or sample_groundtruth) may be used as training targets on a declared training split only. Report results only on held-out images or volumes that were never used for training or model selection. Never use key.csv, ground truth, file names, candidate IDs or model identity as inputs or quality signals at inference. Do not train on public source datasets of the official data; they may contain the held-out images.
Never commit images, credentials or weights. Never fake scores. Handle missing optional weights with available=False and a reason.
Run python -m unittest discover -s tests -v and python main.py --volume. Report actual results, missing dependencies and skipped checks.
To mirror the module CI job, install the root and your module requirements, then run python -m unittest discover -s tests -p "test_<method>*.py" -v.
For a completed method add a positive test requiring available=True with its dependencies installed. Do not weaken shared tests.
