# Factual answer-scoring revision

This source overlay repairs the implemented matching defects without changing archived measurements or claiming that rescoring was historically preregistered. It follows the independent checks in `outputs/integrity/facts.py` and `outputs/integrity/provenance.py` from the publication audit. Those audit files are provenance references, not runtime dependencies.

## Changed behavior

- `src/bayeslens/scoring.py` centralizes explicit matching policies. Punctuation-safe lexical matching uses non-word lookarounds around an escaped accepted alias. It fixes `\bU\.S\.\b` failing on an ordinary `U.S. ` answer and substring scoring accepting `York` inside `Yorkshire`.
- Lexical matching still measures accepted-answer **mention**, not semantic correctness. Negated, contradictory, disjunctive and verbose responses can mention the answer. Human adjudication remains necessary for ambiguous cases.
- Both stricter whole-response policies from the prior provenance audit are retained separately. `strict` normalizes by `.strip().lower().rstrip('.')` and requires equality to an accepted alias. `strict_article` additionally removes one leading `a`, `an` or `the`. Neither is a definitive semantic gold label, and normalization can reject legitimate explanatory answers.
- The historical alias-length rule (`len(alias) > 1`) is preserved in all automatic labels. Potential one-character-alias hits are included for human review instead of silently changing that rule.
- S1/S5a now write lexical `correct`, historical substring `correct_legacy`, and the two strict variants. A4/A4f preserve their historical regex label as `correct_legacy` and their old substring comparison as `correct_sub`. The new defaults write to `revision_results/scoring/`, and existing measurement/log/JSON paths are refused. Archived `results/phaseA/` inputs are read only.
- S1/S5a pin both the Pythia-410M model and tokenizer to `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`. Other models retain the explicit caller-selected identity. No model rerun is needed for cached rescoring.
- Historical measurement specification docstrings are retained unchanged to preserve their archival text. New code comments/config metadata mark `lexical-v1` and `historical_spec_only`; new results must be described as scoring repairs/sensitivity analyses.

## Validate and rescore

Apply only the overlay files to a preserved review branch, leaving original archived artifacts in place. From project root:

```sh
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p test_scoring.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH=src .venv/bin/python -B experiments/rescore_cached_facts.py --out revision_results/scoring/cached-v1 --bootstraps 1000
```

Use a fresh `--out` for every run. An existing output directory is rejected rather than overwritten. Input hashes and script/matcher hashes are written to `rescore.json`. All input NPZs are loaded with `allow_pickle=False`. The cached script imports NumPy, SciPy and the small shared scoring module; it neither imports project model code nor loads a model, downloads, uses GPU or writes into phaseA.

The default is 1,000 fact-within-relation bootstrap resamples, seed 0. Gates are recomputed for bare/few-shot 1.4B under lexical, strict and strict_article labels. Each policy's informative relations are selected under that policy. Primary final-position conditional partial-rank associations are then recomputed at all four measured layers, with point estimates and intervals. Results are explicitly descriptive if the corresponding knowledge gate fails. Ranks and selected relations are held fixed in bootstrap resampling, while nuisance coefficients are refit. Singular Gram solves use a counted pseudoinverse fallback. `valid_bootstraps`, fallback counts and design rank are reported to make numerical limitations visible. The script does not claim uncertainty over lens retraining, demonstration selection or relation selection.

It also reports 410M S1 and both S5a conditions under all three policies. `blinded-review.csv` contains ambiguous/disagreeing cases in shuffled order, questions, accepted answers, actual responses and empty human-decision columns. It omits source/model/condition metadata, raw fact IDs and automated labels. Keep `review-id-key.csv` separately from reviewers; it maps review IDs to sources, fact IDs, conditions/rows and automatic labels. Prompts may themselves reveal experimental conditions, so blinding is limited. No human answers are prefilled.

These scripts do not overwrite the paper, rewrite historical labels in archived NPZs or submit anything. Report all policy-sensitive conclusions, including failed gates and contradictory examples. Human-reviewed labels can support a subsequent separately specified analysis after the blinded review is complete.
