# MaskQC — Challenge 1.8

Run in the repository root alongside this file. The original README stays untouched.
Use Python 3.11, preferably in a fresh virtual environment.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py
python main.py --volume
python main.py --method traditional
~~~

The default synthetic examples require no downloads. All three methods start unavailable. Passing contract tests validates plumbing only. Replace your own method.py and add a positive test before claiming results.

## Dependencies and tests per module
The root requirements.txt covers only the shared loader, pipeline and CLI. Each method keeps its own dependencies in methods/<method>/requirements.txt, with optional extras in methods/<method>/requirements-extra.txt. Method tests are named tests/test_<method>*.py.

~~~sh
python -m pip install -r requirements.txt
python -m pip install -r methods/learned/requirements.txt
python -m unittest discover -s tests -p "test_learned*.py" -v
~~~

Substitute traditional or dinov2 as appropriate. Install every method's requirements in one environment before running the full suite or the complete pipeline.

GitHub Actions runs three layers: shared tests on Windows, macOS and Linux with root requirements only; one job per method with its own requirements; and an integration job with all requirements together.

## Official data for inference checks only
Point --root at the parent of the extracted folders. For SEM place data.csv alongside data/ or alongside the extracted lamella folder. For volumes keep image/ and segmentations/ together.

~~~sh
python main.py --root "PATH_TO_DATA" --list
python main.py --root "PATH_TO_DATA" --sample img_0001
python main.py --root "PATH_TO_DATA" --sample CryoET001 --depth 3
python main.py --root "PATH_TO_DATA" --sample WL001 --depth 3
~~~

Depth selects central pages. Omit it for full-volume runs only when memory permits. A 512 cubed stack with 10 int32 masks and float32 image alone takes 5.5 GiB. Never benchmark previews.
Read TASKS.md and INTERFACE.md. Start from the same shared commit. Example for the traditional owner:

~~~sh
git switch -c feature/traditional
~~~

AI prompt: Read AGENTS.md, TASKS.md and INTERFACE.md. Implement only the traditional module and its own tests. Verify both synthetic cases and report actual results. Substitute dinov2 or learned as appropriate.
