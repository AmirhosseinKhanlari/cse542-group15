# Repository guidance for AI contributors

- Read `docs/index.md` and the relevant guides before changing the pipeline. Inspect the current implementation and tests; documentation may lag behind code.
- When changing behavior, data schema, interfaces, setup, or tests, update the relevant document under `docs/` in the same change. Add new guides to `docs/index.md`; keep examples runnable and distinguish implemented behavior from plans.
- Coordinate changes to shared component contracts and preserve existing teammate work. Keep evaluation labels and metadata separate from model features, and document any assumptions about data splits and label availability.
- Run tests appropriate to the change and report what was verified. Do not claim unimplemented algorithms, retraining, or AWS integration are working.
- Preserve the teammate detector algorithms in `drift_detection/`; run both `python3 -m unittest discover -s tests` and `python3 drift_detection/test_drift_psi.py` for relevant changes. Use unique demo output paths to avoid overwriting results.
- Raw ZIP archives are ignored and may exist locally. Previously committed copies remain in Git history; do not remove local files or rewrite history without an explicit request.
