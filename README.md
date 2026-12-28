# Bayesian Lens

## Current checked workflow (28 December 2026)

The corrected saved-input baseline is `corrected-saved-inputs-v1`. Start with
[the reproduction guide](docs/REPRODUCING.md), which identifies the required
inputs, reference environment, full test collection and isolated analysis runs.

```sh
.venv/bin/python tools/run_tests.py
.venv/bin/python tools/reproduce.py check
.venv/bin/python tools/reproduce.py verify
# Full CPU reanalysis of saved measurements; takes longer:
.venv/bin/python tools/reproduce.py rebuild
```

No manual `PYTHONPATH` is needed. The full test command includes the six numerical
checks missed by plain unittest discovery. Corrected numerical artifacts live
in `reproduction/baseline/`; historical `results/phaseA/` files stay unchanged.
The two author-held/external inputs are documented in the guide. Publication
directories remain local and ignored.

The research narrative below records the original programme and its historical
results. For the retrospective corrections, see [REVISION.md](REVISION.md).

---

**Depth-resolved epistemic uncertainty in transformer language models.**

A research programme on putting a *posterior* over the tuned lens, decomposing an LLM's internal
predictive uncertainty into epistemic and aleatoric components **at every layer**, and using the
result to detect hallucination and recalibrate inference.

> **Concluded, 2026-11-16.** The programme is closed.
> - **The epistemic reading failed.** It failed every test on `pythia-410m`. On `pythia-1.4b`,
>   the registered verdict is NOTHING (A4f, note §3.8).
> - **A2 is closed** as explained by the model's own confidence.
> - **What survives:** the lens's disagreement predicts the lens's own reading error, but a
>   single translator's estimate norm carries most of that signal. Four method notes also
>   stand.
> - **The write-up is final:** [`docs/12-negative-methods-note.md`](docs/12-negative-methods-note.md)
>   and the research log, closing entry 2026-11-16.
> - No further experiments are planned. The status paragraph below is kept as history.

Status (history): **Phase 0, S0 and a first S1 complete on `pythia-410m` (2026-11-10).** The ridge lens
passes G0 and the decomposition passes G1 on 49k held-out positions: lens disagreement is stable
and is not a function of entropy. But it does **not** behave like the model's epistemic
uncertainty. It is highest where the model ends up confident, and what it predicts is where the
lens misreads the model. **Gate G2 fails** on 1,525 PopQA facts: with subject length held fixed,
disagreement rises with the subject's frequency in the Pile instead of falling, the same holds
for subject–object co-occurrence, and it is higher on facts the model gets right. That test is
weak, because `pythia-410m` knows only 7% of those facts. The fallback "readability" claim below is supported, and it holds beyond the leverage of the state, on natural text and on the fact prompts (2026-11-11); the epistemic claim is not. A direct test put the answer in the prompt (S5a, 2026-11-11): disagreement then rises at layers 8–13 and falls from layer 16, so the pre-registered verdict is neither; what the fall at depth reflects is open. Used as a flag for lens error on held-out natural text, disagreement passes a pre-registered usefulness test with a small gain (6% to 8% less KL left than a baseline flag at 20% rejection); the gain is specific to KL and does not carry over to prompts that supply the answer. A follow-up on unused facts (S5b) replicates the S5a pattern and shows that a false statement about the subject, and at depth a sentence that only mentions it, reproduce it: disagreement moves with the prompt while the model's retrieval does not improve. On 21,216 fresh held-out positions the flag passes two more pre-registered tests (gain 6% to 8% again, also against a single translator's own entropy), but an exploratory check then shows that the norm of a single translator's estimate gives the same gain, and with it in the baseline the ensemble adds 0.3% to 1.6% (2026-11-11, sixth log entry): the flag is not a case for an ensemble. A pre-registered follow-up on documents nothing had read confirms the norm (4% to 8%) and puts the ensemble's addition beyond it at 1% to 3%, and a second ensemble trained on the tuned-lens KL objective gets the same labels with one exception at layer 8; an exploratory split then shows that much of every KL gain is higher model entropy among the kept positions, not lower cross-entropy, and with cross-entropy as the error no single addition gains 2% (2026-11-12). What
survives is written down in [`docs/11-artifacts.md`](docs/11-artifacts.md); see also the latest
entries in [`docs/00-research-log.md`](docs/00-research-log.md). The negative results and four
method notes are drafted as one note for outside readers in
[`docs/12-negative-methods-note.md`](docs/12-negative-methods-note.md) (2026-11-13).
Literature audit: snippet level as of **2026-11-10** for the original programme; the papers nearest to the note were read on **2026-11-14** ([`docs/01`](docs/01-related-work-and-novelty.md) §8).

---

## The one-paragraph pitch

The tuned lens decodes every hidden state of a frozen transformer into a distribution over the
vocabulary — but its translator is a **point estimate**. Replace it with a posterior, and each layer
yields a *distribution over next-token distributions*. The standard BALD identity then splits
uncertainty at every depth into **epistemic** (posterior lenses disagree about the next token) and
**aleatoric** (they agree that the answer is genuinely uncertain), giving three trajectories through
the network. The central hypothesis is that these trajectories reveal a phenomenon that no
total-uncertainty method can see: **hallucinating models lock in an answer before — or without ever —
resolving their epistemic uncertainty.** Confidence without evidence, measurable as a gap between two
depths.

---

## Why this is not already done

The nearest prior work, and how it differs (full audit in [`docs/01`](docs/01-related-work-and-novelty.md)):

- **Tuned lens** (Belrose et al. 2023) — point estimate; no posterior, no decomposition.
- **"Bayesian Linear Lens"** (Dakhmouche et al., NeurIPS 2025 wkshp, arXiv 2510.04108) — **the name
  is taken, the method is not.** It fits class-conditional Bayesian ridge models on
  *activation-to-activation* maps, needs correctness labels, never projects to the vocabulary, does
  no epistemic/aleatoric decomposition, and makes no inference-time intervention.
- **TriLens** (arXiv 2606.01033, June 2026; full text checked) — supervised detection from per-layer
  logit-lens entropy of MHSA, FFN, and residual writes. It measures **total** uncertainty only and
  reports no posterior or BALD decomposition.
- **HalluTracer** (arXiv 2608.16353, August 2026) — supervised truthfulness probes at every layer,
  combined by depth averaging. It makes generic "full-depth trajectories are new" language
  indefensible, but does not measure posterior spread, ECD, or the ECD–LID gap.
- **Noise-injection UQ** (Liu et al., ICLR 2026; arXiv 2502.03799) — perturbs model parameters or
  activations to expose Bayesian model uncertainty during repeated generation. It is the strongest
  model-posterior comparator, but is neither a vocabulary lens nor a per-layer BALD trajectory.
- **Bayesian Geometry of Transformer Attention** (arXiv 2512.22471) — shows the residual stream is a
  "belief substrate", but only in toy models with analytic posteriors; no per-token estimation, no
  calibration. **We attack exactly the gap it leaves open.**
- **DoLa** (arXiv 2309.03883) — contrasts two point estimates across depth and *sharpens*. We shrink
  toward a prior in proportion to epistemic uncertainty — the direction calibration actually needs.

**⚠ Several near-neighbour papers remain abstract- or snippet-only.** See the verification checklist
in [`docs/01`](docs/01-related-work-and-novelty.md) §7. Novelty claims remain provisional until it is
cleared and the search is rerun immediately before submission.

---

## Core contributions claimed

| | Claim |
|---|---|
| **N1** | Posterior over tuned-lens translators → distribution over vocabulary distributions per layer |
| **N2** | Per-layer BALD decomposition of an LLM's internal predictive distribution |
| **N3** | **Confidence-without-evidence gap** `Δ = ECD − LID` as a hallucination signature |
| **N4** | **Epistemic uncertainty grounded in measured pretraining frequency and controlled knowledge implantation** — not in correctness labels |
| **N5** | *Posterior-derived epistemic reduction* attributed to attention vs MLP and validated causally—not generic layer attribution |
| **N6** | Epistemic-proportional shrinkage from a sampling-free lens estimator (Laplace bridge), targeted at ~7–10% overhead |

**Lead with N3 + N4.** N1/N2 are constructions a competent group could replicate in a month; a
validated *phenomenon* with a rigorous ground-truth anchor is durable.

---

## The honest caveat, stated up front

The posterior is over the **lens**, not the model. So `U_epi` is literally *the lens's uncertainty
about how to read the model* — calling it the model's epistemic uncertainty is an inferential leap
that must be **earned empirically**. Earning it is what experiments S1 and S2 are for. If they fail,
the fallback claim is weaker but still honest: a depth-resolved measure of residual-stream
readability that predicts hallucination.

This is the programme's central conceptual liability and is tracked as [R2](docs/07-risks.md).

---

## Documentation

| Doc | Contents |
|---|---|
| **[`09-getting-started.md`](docs/09-getting-started.md)** | **⭐ Start here.** Six small steps to the first real result — the on-ramp before the sprint |
| [`00-research-log.md`](docs/00-research-log.md) | Dated log: provenance of every finding, decisions D-01…D-25, open items |
| [`01-related-work-and-novelty.md`](docs/01-related-work-and-novelty.md) | Full prior-art audit, verification status per paper, defensible novelty claims |
| [`02-method.md`](docs/02-method.md) | The math: posterior constructions, BALD decomposition, Laplace bridge, cost model |
| [`03-research-plan.md`](docs/03-research-plan.md) | Hypotheses H0–H6, six phases, model roster, publication strategy |
| [`04-experiments.md`](docs/04-experiments.md) | Specs S0–S10, including the frequency-grounding and knowledge-implantation anchors |
| [`05-compute-and-infra.md`](docs/05-compute-and-infra.md) | DGX Spark budget, shared-machine rules, repo layout |
| [`06-speculative-directions.md`](docs/06-speculative-directions.md) | D1–D14: SAE attribution, unlearning verification, watching facts being learned, … |
| [`07-risks.md`](docs/07-risks.md) | Failure modes, mitigations, and **kill criteria with decision gates** |
| [`08-one-week-sprint.md`](docs/08-one-week-sprint.md) | **Compressed 7-day plan → arXiv preprint + workshop paper**, with cut list and fallbacks |
| [`10-epistemic-steering-proposal.md`](docs/10-epistemic-steering-proposal.md) | **On hold (S11).** Proposal and plan: steering epistemic and aleatoric uncertainty separately; hypotheses H7–H10, gates G6–G8 |
| [`11-artifacts.md`](docs/11-artifacts.md) | By-products A1–A4: what survives the G2 failure. Not interesting enough to lead a paper, still worth keeping |
| [`12-negative-methods-note.md`](docs/12-negative-methods-note.md) | **Final note for outside readers.** The negative results on `pythia-410m` and `pythia-1.4b` and four method notes, self-contained, with how far each cited paper was read. Condensed web page (private): https://claude.ai/artifact/URG8QVPVctYiSF688ddZEe |
| [`references.bib`](docs/references.bib) | BibTeX for every source the note cites, from arXiv, ACL Anthology, DOI and PMLR records |

---

## Materials for a paper

Everything a write-up needs is in this repository except the lens weights and fitting
statistics (about 9 GB, see below).

- **Text:** [`docs/12-negative-methods-note.md`](docs/12-negative-methods-note.md). Its §8 maps
  every section to the scripts, outputs and log entry behind it.
- **Numbers:** every reported value is in a JSON or log under `results/phaseA/`; the
  per-position measures are in the `*_measures.npz` files there, so any figure can be redrawn
  without the weights.
- **Figures** (`results/phaseA/`; PNG, and PDF for the two new ones):

  | Figure | Note section | Made by |
  |---|---|---|
  | `s0_summary.png` | §3.1, §3.2, §3.5 | `experiments/s0_analysis.py` |
  | `s1_summary.png`, `s1_primary_summary.png` | §3.3, §4.1 | `experiments/s1_analysis.py` |
  | `s5a_summary.png`, `s5b_summary.png` | §3.4 | `experiments/s5a_analysis.py`, `s5b_analysis.py` |
  | `fig_flag_gains.{png,pdf}` | §3.6 test 5, §3.7, §6 item 2 | `experiments/paper_figures.py` |
  | `fig_14b_answered.{png,pdf}` | §3.8 | `experiments/paper_figures.py` |
  | `step4_*.png` | §2 (ensemble construction) | `experiments/step4_decomposition.py` |

  `paper_figures.py` reads saved outputs only and asserts every plotted range against the
  note's tables. Run it with `.venv/bin/python experiments/paper_figures.py`.
- **Bibliography:** [`docs/references.bib`](docs/references.bib).
- **Review trail:** `results/phaseA/review_codex_*.txt` and the research log.

**Data not redistributed here.** PopQA (Mallen et al. 2023) is read from
`data/popqa/test.tsv`: the `test.tsv` file of the Hugging Face dataset `akariasai/PopQA`. The
copy used has 14,268 lines and SHA-256
`9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b`; check a fresh download
against it before rerunning the fact experiments. The fitting and held-out text is
`NeelNanda/pile-10k`, downloaded by the scripts.

**Not in the repository:** the five lens weight files (`*.pt`, 4.6 GB) and the 410m fitting
statistics (`results/phaseA/stats/`, 4.6 GB), and `results/phaseA/s0_measures.npz` (116 MB).
All three can be rebuilt by the scripts listed in note §8, at a cost of hours of CPU time.

---

## The gate that decides everything

> Fit a bootstrap lens posterior on Pythia-1.4B. Compute `U_epi(l)` and `U_ale(l)` on factual-recall
> prompts stratified by **pretraining-corpus frequency**. Check that `U_epi` decreases with frequency
> while `U_ale` does not.

If both move together, the decomposition is one thing wearing two hats and the premise is wrong.
This is cheap to reach and is deliberately scheduled early (gates **G1**/**G2** in
[`docs/07`](docs/07-risks.md)).

---

## Hardware

Single NVIDIA GB10 (DGX Spark), 121 GB unified memory, **shared with a running job that must not be
disturbed**. Disk (153 GB free) is the binding constraint, so the pipeline **never stores
activations** — it streams sufficient statistics (`XᵀX`, `Xᵀy`), which is exact for the closed-form
lenses and lets a `K=32` bootstrap ensemble cost roughly the same as a single fit.

The whole programme is designed to fit on this one machine: ≈4 months to a submittable
main-conference paper, with a workshop paper available after Phase 3.

---

## Next actions

*The programme was closed on 2026-11-16. The list below records where each item ended. Nothing
is scheduled.*

1. **Whether to show the note to anyone outside is still the owner's decision.**
   [`docs/12-negative-methods-note.md`](docs/12-negative-methods-note.md) is final as of
   2026-11-16.
2. **Prior-art reads: done for the nearest papers on 2026-11-14**
   and finished on 2026-11-15 ([`docs/01`](docs/01-related-work-and-novelty.md) §8–§9):
   thirteen papers, ten searches; nothing found pre-empts the note. The last four sources
   (arXiv 2510.04013, ESANN ES2026-221, Pearson 1897, Geifman and El-Yaniv 2017) were read on
   2026-11-16 (`docs/01` §10); note §7 was reviewed by Codex on 2026-11-15 and its fixes applied.
3. **A4 on `pythia-1.4b`: done on 2026-11-15.** Bare prompts failed the gate (10.1%); with
   few-shot prompts the gate passed and the registered verdict is NOTHING, robust to copied
   answers, demonstration overlap and single relations (note §3.8). A2's positive association
   is substantially attenuated by the model-output controls. No further experiment is planned; a larger model
   would exceed what this machine and disk cap comfortably allow. The subject-position
   secondary was rerun with the correct covariates on 2026-11-16: every label "nothing".
4. **The model's own error as a flag target: done on 2026-11-16** (note §6 item 2). The norm
   and the ensemble add little beyond the baseline (M-i not confirmed, M-ii nothing material).
   No further experiment on the error flag is planned.
5. **Not run, by decision (2026-11-16):** A4 with "known" labels that hold across several
   independent demonstration sets. Stricter labels would leave too few known facts on
   `pythia-1.4b`. A convincing test needs a model that answers far more facts than this
   machine allows.
6. **Left open at closure:**
   - `guard.py` reads the wrong memory figure on this machine, so every GPU run is refused.
   - The designed prompt mix for S0 was never built.
   - A secondary output of `a1_utility.py` contains a NaN.
   - The 410m statistics, 4.6 GB under `results/phaseA/stats`, could be archived.
