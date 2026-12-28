# Bayesian Lens · author review, 26 December 2026

This is a retrospective correction on Spark branch `review/integrity-20261226`, based on `e2e2ada66254583ed4fee6ba2baabefceaff5f54`. The paper materials were originally outside Git. The patch adds their revised sources, so compare the manuscripts against the preserved original. Use the patch only in an independent clean checkout. The historical project, untracked materials and original outputs remain available on Spark.

## Author decisions before submission

1. Retain the narrow result about predicting divergence of a lens from its model. Avoid claiming a calibrated measure of model knowledge. Approve the revised claims, the changed tables and captions, and the retrospective status of these checks.
2. Give reviewers only `priority-review.csv` initially. Two independent readers can record 1, 0 or uncertain in human_correct and an explanation in human_reason. Preserve review_id. Resolve disagreements without model scores and keep a dated decision log. The 46 flagged cases cover the 20 changed 410M labels and the 26 ambiguous few-shot cases. This targeted sample cannot estimate the general error rate. The wider review sheet contains 1,831 candidates. Reviewers may infer conditions from wording. Keep review-id-key.csv private. Decide on rules for negation, elaboration, aliases and multiple answers before reviewing. Any human-derived labels require a separate analysis through gates, relation selection, exclusions and effect estimates.
3. Confirm authorship, affiliations, AI disclosure, data-sharing terms and the journal's rules on substantive AI assistance before using this draft. The earlier SOI policy review found different language in the submission procedure and AI policy. This draft includes substantive AI-assisted changes. Human sign-off alone may be insufficient. The journal has not confirmed eligibility. No submission or external deposit was made.

## Evidence for the manuscript

All paths below are relative to revision_results unless indicated. Gains are proportions, and the manuscript uses percentages. Intervals are pointwise and conditional on fitted lenses.

- **Table 3, rows 1–4b.** Original arrays in results/phaseA include s0_measures, s0_leverage, a1_fresh_measures and token_counts_fit_docs. For each document fold, exclude training positions sharing any held-out 512-token window before transforming features or fitting. Retain 80% of positions by predicted risk. Gain equals one minus retained mean KL with extra features divided by retained mean KL under the baseline. Original and revised estimates and limits are paired by layer in comparison.csv. Row 2 uses fixed transfer. The numbers of strong layers in rows 1, 2, 3, 4a and 4b remain 13, 13, 13, 12 and 0. See splits/*.folds.json, validation/early.json and validation/verified.json.
- **Table 3, row 5, Fig. 2 and Table 4.** The frozen predictor evaluation on 21,216 positions uses a1_norm_measures. The norm reduced retained divergence by 4.29–7.99% over the baseline. Disagreement added 0.95–2.70% relative to the improved baseline. The effects are successive relative reductions. The KL-trained lens at layer 8 remains uncertain at 4.93% with interval 2.64–7.65%. See validation/risks.json and validation/blocks.json. The block checks address dependence conditional on the existing training run.
- **410M answer counts.** Scoring literal alias mentions with non-word boundaries changed bare, prompted and control counts from 105, 1,464 and 139 to 97, 1,461 and 130 out of 1,525 each. Table 1 uses subject frequencies. See scoring/corrected/rescore.json and validation/assays.json.
- **1.4B, Fig. 3.** Bare prompts failed at 200/1,979. Few-shot results were 321/1,979 (16.22%), 295/1,979 (14.91%) and 304/1,979 (15.36%) for lexical, whole-line and article-normalized whole-line matching. The middle variant failed the 15% condition. Retain all variants as descriptive, with the historical rule identified. Each has eight informative relations and 949 eligible facts. A measure needs at least three of four correlations at or above +0.10 with lower bound above zero, or at or below −0.10 with upper bound below zero. None qualified. The aggregate code counts qualifying measures by direction and separately checks raw spread. Its label NOTHING means no strong measure qualified. Equivalence was never tested.
- **Sensitivity.** See scoring/corrected/sensitivities.json for all three sets of adjusted estimates, corrected subject controls (S3), original substring comparator (S4), exclusion of scored demonstration-object matches (S7), the fixed historical answer-overlap screen (S8) and eight leave-one-relation-out runs (S9). S7 excluded 78, 77 and 78 responses respectively. It conditions on successes. S8 excluded 249 and left 616 eligible facts with 171, 157 and 164 hits respectively. The historical S8 correlations +0.109, −0.109, −0.129 reverse sign. None of these exclusions changed the primary classification. Matching a demonstration object cannot establish copying.

## Current reproduction workflow

The original scientific scripts and the evidence descriptions above are retained.
Use [docs/REPRODUCING.md](docs/REPRODUCING.md) for the supported commands.
The corrected numerical baseline is now tracked under `reproduction/baseline/`,
separately from the historical `results/phaseA/` outputs and private reviewer material.

```sh
.venv/bin/python tools/run_tests.py
.venv/bin/python tools/reproduce.py check
.venv/bin/python tools/reproduce.py verify
# Complete reanalysis from saved measurements, without model training:
.venv/bin/python tools/reproduce.py rebuild
```

These commands work from the main checkout. Another checkout can use its own
Python environment and `--inputs-root /path/to/bayesian-lens` to find the saved
measurements. They do not need the separate revised worktree or manuscript files.
The full rebuild runs the same analysis and validation scripts, with unchanged
scoring, folds, seeds, bootstrap counts and layer criteria. Each run writes only
to a fresh isolated output directory and compares its numerical artifacts with
the fixed baseline.

Private human-review sheets and keys remain outside Git. Journal templates,
Word/PDF exports and manuscript builders are optional local publication tooling;
they are intentionally excluded from this experimental reproduction workflow.
