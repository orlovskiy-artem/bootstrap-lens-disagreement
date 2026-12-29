# Bootstrap Lens Disagreement

Research code for testing whether disagreement among bootstrap-fitted lens
translators measures a language model's epistemic uncertainty, or instead
reflects error in interpreting its hidden states.

The experiments use **Pythia-410M and Pythia-1.4B**, each with 24 transformer
blocks. The language models stay frozen; only the lens translators are fitted.

## What the experiments do

At an intermediate layer, each lens translates a hidden state into an estimate
of the model's final hidden state. The model's final LayerNorm and output
projection convert that estimate into next-token probabilities. An ensemble of
16 translators, fitted on resampled text chunks, produces 16 such predictions.

The analyses measure their disagreement and test its relationship to natural-text
prediction, factual answering, prompt changes, and lens error. Here, **lens
error** is `KL(model's final distribution || lens distribution)` at the same
token position. It measures fidelity to the model, not factual correctness.

## Main findings and limits

- The experiments do **not establish that bootstrap lens disagreement measures
  what the language model knows**. Failure to meet a criterion is not an
  equivalence test or proof that no association exists.
- Disagreement helps flag lens error, but the norm of a single translator's
  estimated hidden state explains much of the gain. On 21,216 fresh Pythia-410M
  positions, rejecting the riskiest 20% with norm features reduced retained mean
  KL by 4.3–8.0% over the baseline across layers. Adding disagreement reduced it
  by a further 1.0–2.7% relative to that improved baseline.
- Lower retained KL can partly reflect higher model entropy among the retained
  positions. It does not automatically imply better factual answers or lower
  cross-entropy.
- Results cover two Pythia models. They support only limited generalization to
  transformer language models more broadly. Factual results also depend on the
  answer-scoring rule.
- Evaluated facts were not guaranteed absent from lens-fitting text. See the
  [factual-overlap warning](LENS_FACT_OVERLAP_WARNING.md), including the confirmed
  Linden Ashby example. Exposure alone does not demonstrate memorization or a
  causal effect on the results.

See [REVISION.md](REVISION.md) for corrected estimates, scoring sensitivities,
and the retrospective status of the review checks.

## Run tests and reproduce the analysis

From the repository root, using a prepared Python environment:

```sh
# Complete test collection: unittest cases and standalone numerical tests
.venv/bin/python tools/run_tests.py

# Validate inputs, scientific sources, and baseline checksums; writes nothing
.venv/bin/python tools/reproduce.py check

# Verify the saved corrected evidence in an isolated workspace
.venv/bin/python tools/reproduce.py verify

# Rerun the full analysis from saved measurements and cached responses
.venv/bin/python tools/reproduce.py rebuild
```

The checked workflow passes **41 tests**, verifies **255 cross-artifact scalar
checks**, and rebuilds **17 baseline artifacts** through 12 analysis stages.
Artifact comparisons use absolute tolerance `1e-9`, zero relative tolerance,
and exact categorical matches.

`verify` checks saved evidence; `rebuild` recomputes the underlying analyses.
Neither command retrains lenses, loads language-model weights, or generates new
responses. Runs write to fresh, ignored directories under `reproduction-runs/`
and refuse to overwrite existing output directories. No manual `PYTHONPATH`
setup is needed.

Read the [reproduction guide](docs/REPRODUCING.md) for environment details,
input checksums, custom output paths, and `--inputs-root` for using saved inputs
from another checkout.

## Environment and required data

The reference environment uses Python 3.12; package versions are recorded in
[reproduction/environment.json](reproduction/environment.json). Tests require
NumPy, SciPy, and PyTorch. The environment record is not a portable lockfile or
an automatic installer.

**A fresh clone needs two additional inputs before reproduction can pass:**

- `results/phaseA/s0_measures.npz`: the original author-held measurement array.
- `data/popqa/test.tsv`: the original PopQA input from `akariasai/PopQA`.

Their expected SHA-256 hashes are in
[revision_checks/inputs.json](revision_checks/inputs.json). The workflow checks
all 42 saved inputs and does not download missing data. Newly generated
measurements must not silently replace the fixed historical inputs.

The original lens-fitting text comes from `NeelNanda/pile-10k`. Lens weights
and fitting statistics are outside Git and are unnecessary for the saved-input
rebuild. Starting again from raw text is a separate workflow; consult the
historical experiment documentation before doing so.

## Repository map

| Path | Contents |
| --- | --- |
| `src/bayeslens/` | Lens fitting, uncertainty decomposition, data handling, scoring, and provenance |
| `experiments/` | Original fitting, measurement, analysis, and sensitivity scripts |
| `revision_checks/` | Validation scripts and the saved-input checksum manifest |
| `reproduction/baseline/` | Corrected numerical baseline: `corrected-saved-inputs-v1` |
| `results/phaseA/` | Historical measurements, outputs, figures, and logs |
| `tools/` | Complete test runner and isolated reproduction workflow |
| `tests/` | Numerical, scoring, provenance, split, and workflow checks |
| `docs/` | Reproduction guide, methods, experiment specifications, and research history |

Use `reproduction/baseline/` for the corrected saved-input results. Historical
files in `results/phaseA/` remain unchanged and may contain superseded estimates.
Manuscripts, journal material, and private reviewer sheets are excluded from
the experimental workflow and kept outside Git.

## Further reading

- [Reproduction guide](docs/REPRODUCING.md)
- [Corrections and evidence](REVISION.md)
- [Factual-overlap warning](LENS_FACT_OVERLAP_WARNING.md)
- [Method](docs/02-method.md) and [experiment specifications](docs/04-experiments.md)
- [Research log](docs/00-research-log.md)
- [Historical negative-results note](docs/12-negative-methods-note.md)

The research plans and historical note document the original programme. Read
them alongside the corrections above; proposed extensions are not completed
experiments or validated findings.
