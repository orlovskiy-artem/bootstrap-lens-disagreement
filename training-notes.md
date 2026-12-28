# Training/provenance repair overlay

This overlay modifies only the listed source files and adds a stdlib provenance helper and unittest regression checks. Original snapshot `work/spark-research` is unchanged. All historical experiment module docstrings remain byte-for-byte equivalent after AST extraction, with their hashes stored in `tests/historical-docstring-hashes.json`.

## Changes

- A4 `--scratch` now means a scratch **parent**. A unique task-owned child is allocated with a marker/token. Cleanup validates ownership and removes only that child, retaining the parent and unrelated files. Failed runs retain their child for diagnosis. A4 deliberately starts a fresh child instead of implicitly resuming unverified old scratch statistics.
- Step2 training chunks are bound to a manifest containing immutable model revision, actual fitting-window bytes, sampling/chunk/filter parameters and source fingerprints. Calibration is kept within this bound cache. A legacy cache with no manifest or an inconsistent identity is rejected without altering it. Use a fresh `--out` for corrected training; this does not establish that old statistics were corrupt.
- S0 per-layer caches include input-window, both lens-file, model-revision and source fingerprints, plus a checked manifest. Changing a lens or input produces a different cache identity instead of reusing stale measures.
- Both model and tokenizer loads in changed 410M entry points use historical verified commit `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`. Generic `--model` entry points accept `--revision` for other verified immutable commits. No implicit mutable-branch fallback is allowed. Recorded lens metadata mismatches fail; a legacy lens lacking revision metadata emits an explicit warning and requires provenance verification. New KL lens files record the revision.
- Updated files: `step2_ridge_lens.py`, `s0_measure.py`, `a1_fresh_measure.py`, `a1_norm_train.py`, `a1_norm_measure.py`, `s0_leverage.py`, `step3_posterior.py`, `step4_decomposition.py`, `step4b_sharpness_check.py`, `s5b_measure.py`, `a4_fit.py` and new `src/bayeslens/provenance.py`.
- See REVISION.md for the separate changes to other measurement, scoring and risk analysis files.

## Validation

From the combined research checkout after applying this overlay:

```
python -m unittest discover -s tests -p test_training_provenance.py -v
python -m compileall -q src experiments
```

Local overlay validation used `python -m unittest discover -s work/fix-training/tests -v` and compilation of its `src` and `experiments` directories. Eight tests pass, covering cache restart, changed identity rejection, legacy/corrupt manifests, parent/sibling preservation, wrong ownership, symlink cleanup refusal, model/lens revision mismatch, file/source fingerprints, revision keywords at every changed load, and preservation of original module docstrings. Tests use stdlib only and require neither pytest nor ML dependencies.

Model loading, training and numerical outputs were not rerun here. The repair changes run identity and safety, rather than historical scientific labels. Whole-array hashing reads at most the existing token-window buffer and lens files sequentially. Source fingerprints intentionally invalidate cache reuse when source code changes. Copy tests/historical-docstring-hashes.json together with the unittest file.
