# Reproducing the corrected saved-input results

The current baseline is `corrected-saved-inputs-v1`, described in
`reproduction/manifest.json`. It contains 17 numerical JSON/CSV artifacts from
the corrected analysis, with SHA-256 identities for the 60 unchanged scientific
source/manifest files and the 42 required saved inputs. Historical
`results/phaseA/` outputs remain unchanged and are not the corrected baseline.

## One complete test command

From the project root, using the existing Spark environment:

```sh
.venv/bin/python tools/run_tests.py
```

This collects both unittest classes and standalone `test_*` functions, including
the six numerical uncertainty tests. Import errors and failed checks cause a
nonzero exit. No manual `PYTHONPATH` setup is needed. NumPy, SciPy and PyTorch
must be installed in the selected Python environment; tests do not load models.

## Check prerequisites without writing files

```sh
.venv/bin/python tools/reproduce.py check
```

The check validates every scientific source, input and baseline checksum. It
reports missing or changed files before starting a run. Use Python 3.12 and the
recorded reference package versions in `reproduction/environment.json` when
reproducing the original numerical environment. This is an environment record,
not a claim that the GPU environment is portable to every machine.

Most saved inputs are tracked under `results/phaseA/`. Two are deliberately not
in Git:

- `results/phaseA/s0_measures.npz`: obtain the existing author-held array with
  the checksum in `revision_checks/inputs.json`. A new measurement run can have
  different metadata or numeric bytes; it must not be substituted silently for
  this fixed historical input and would require a separately reviewed baseline.
- `data/popqa/test.tsv`: the PopQA dataset input described in README. Obtain the
  original dataset file and verify the checksum in the same manifest.

A fresh clone therefore cannot reproduce results until those inputs and the
required Python dependencies are supplied. The workflow never downloads data or
models automatically. On Spark the existing main checkout already holds all 42
inputs. From another checkout, point at it explicitly:

```sh
../bayesian-lens/.venv/bin/python tools/reproduce.py check \
  --inputs-root ../bayesian-lens
```

## Verify the saved corrected evidence

```sh
.venv/bin/python tools/reproduce.py verify
```

This creates a fresh run under ignored `reproduction-runs/`, copies the saved
inputs and baseline into an isolated workspace, and runs the existing
`revision_checks/verify_revision.py` unchanged. It checks the 255 cross-artifact
scalars, fold diagnostics, scoring provenance and gate results, then compares
all output artifacts with the baseline. **This mode verifies saved evidence; it
does not independently rerun every underlying regression or bootstrap.**

## Rebuild the evidence from saved measurements

```sh
.venv/bin/python tools/reproduce.py rebuild
```

The complete offline CPU workflow runs the existing scripts in this order:

1. `a1_utility`, `a1_utility_sensitivity`, `a1_fresh_analysis`,
   `a1_fresh_explore`.
2. `rescore_cached_facts`, with the original 1,000 bootstraps and seed 0.
3. Independent `early`, `assays`, `facts`, `risks` and `blocks` checks.
4. `verify_revision` and factual sensitivity replay.

It recomputes analyses from cached measurements and responses. It does not
retrain lenses, load model weights or regenerate responses. BLAS/OpenMP thread
counts are limited to two. This is slower than verification and may take a
substantial amount of CPU time.

Both modes accept `--inputs-root` and `--output`. Existing output directories
are refused, including empty ones. Sources and measurements are copied rather
than linked to writable results. Run output is prohibited inside the input,
baseline, scientific-source and publication directories.

```sh
.venv/bin/python tools/reproduce.py rebuild \
  --inputs-root /path/to/saved-input-checkout \
  --output /path/to/a-new-run
```

## Reading the result

Each run contains `run-report.json`, per-step logs, and a workspace with its own
`revision_results/`. A failed command or comparison produces a nonzero exit and
a failed report. Successful runs also recheck the original inputs, scientific
sources and baseline hashes to establish that they were unchanged.

Comparisons require identical structure and categorical values and use absolute
numeric tolerance `1e-9` with zero relative tolerance. Undefined correlations
already represented by NaN in the original baseline must remain undefined in
the same positions; a finite/NaN change fails. Existing undefined values are
preserved rather than silently replaced. Counts, criteria, seeds and scoring
policies are not changed by this workflow.

The tracked baseline intentionally excludes manuscript files, journal material,
private reviewer sheets and reviewer-key CSVs. Publication directories and all
new run outputs remain ignored. Keep historical result files immutable; future
scientific changes require an explicitly reviewed new baseline and provenance.
