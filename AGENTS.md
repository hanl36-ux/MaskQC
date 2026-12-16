Read INTERFACE.md, TASKS.md and START_HERE.md before editing.
Only edit your assigned method directory and tests/test_<method>.py. Integration owner manages shared files.
Use Python 3.11 compatible code. No cross-method imports. Lazy-load optional packages and document them in your own requirements.txt.
Keep official files out of training. Do not read key.csv, sample_groundtruth or filenames as quality signals.
Never commit images, credentials or weights. Never fake scores. Handle missing optional weights with available=False and a reason.
Run python -m unittest discover -s tests -v and python main.py --volume. Report actual results, missing dependencies and skipped checks.
For a completed method add a positive test requiring available=True with its dependencies installed. Do not weaken shared tests.
