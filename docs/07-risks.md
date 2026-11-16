# Risks, Failure Modes, and Kill Criteria

Written before results exist, so that the criteria cannot be rationalised afterwards.

---

## R1 — The decomposition is degenerate *(highest probability, gates everything)*

**Risk.** `U_epi` turns out to be a near-monotone function of `U_ale` or of `U_tot`, so the
"decomposition" carries no information beyond plain entropy. Empirically, MI-based epistemic terms
often correlate strongly with total entropy simply because both scale with the flatness of the
predictive distribution.

**Detection.** S0, run first and cheaply.

**Kill criterion.** ρ(U_epi, U_ale) > 0.9 across the broad prompt distribution **and** `U_epi` adds
no incremental signal over `U_tot` in a nested comparison → the framing is wrong.

**Mitigations before killing:**
- Normalise: study `U_epi / U_tot` (the *epistemic fraction*) rather than raw MI.
- Broaden the posterior — an over-concentrated posterior drives `U_epi → 0` and manufactures
  degeneracy. Tune the prior/temperature deliberately and report sensitivity.
- Check at multiple depths; degeneracy at the final layer says little about mid-network behaviour,
  where the interesting structure should live.

---

## R2 — Lens uncertainty ≠ model uncertainty *(highest conceptual severity)*

**Risk.** The posterior is over the *translator*, so we may be measuring "how hard is this hidden
state to read" rather than "what does the model not know." A sharp reviewer will press exactly here.

**This is the programme's central conceptual liability and must be addressed empirically, not
rhetorically.** S1 and S2 exist for this. If `U_epi` tracks pretraining frequency and implanted
exposure count, the epistemic reading is earned. If it does not, we must retreat to the weaker but
still honest claim: *"a depth-resolved measure of residual-stream readability that predicts
hallucination"* — publishable, but a smaller paper.

**Additional control.** Train the lens on corpus `D₁` and evaluate on text from `D₂`. If `U_epi`
depends more on the `D₁/D₂` mismatch than on the model's knowledge, we are measuring lens
domain-shift. Report this ratio explicitly.

---

## R3 — Affine translators are the wrong abstraction

**Risk.** *The Shape of Beliefs* (2602.02315) argues beliefs live on **curved** manifolds and that
linear probes are "often inadequate abstractions." Our translator is affine; a Gaussian posterior
over an affine map may fail to represent the relevant uncertainty.

**Mitigation.** Ablate with a shallow MLP translator (posterior via last-layer Laplace or ensemble).
If nonlinear translators materially change conclusions, report it — that is itself a contribution to
the lens literature, not a defeat.

---

## R4 — Scooped

**Risk.** Real and immediate. TriLens (June 2026) already uses depth-wise entropy, HalluTracer
(August 2026) uses supervised truth probes across depth, and Liu et al. (ICLR 2026) estimate Bayesian
uncertainty through model/activation perturbations. None combines a posterior over lens translators
with layer-wise BALD in the targeted search, but the safe novelty claim is now the specific
construction and its grounding—not uncertainty across depth in general.

**Mitigations.**
- Ship a workshop paper right after Phase 3 to plant a flag.
- Prioritise the parts that are hardest to replicate quickly: **S1/S2 grounding** (needs corpus
  indexing and continued pretraining — weeks of work, not days) over the construction itself (a
  competent group could build the posterior lens in a month).
- Treat HalluTracer and noise injection as mandatory, compute-matched comparators; a result that only
  beats entropy baselines is no longer sufficient.
- Re-run the verification checklist (`01-related-work` §7) monthly, and check OpenReview, not just
  arXiv.

---

## R5 — Not enough headroom over baselines

**Risk.** `U_epi` beats MSP by 1–2 AUROC points and nothing more. Note that BLL itself reported only
small gains over a raw-hidden-states baseline — this outcome is quite likely.

**Response.** This is precisely why the programme is not structured around a leaderboard delta
(`03-research-plan.md` §What makes this a paper). If S1/S2/S8 succeed, the paper stands on the
phenomenon and the mechanism even with modest detection numbers. **Do not let a weak AUROC trigger
metric-fishing** — that path leads to an unpublishable and unreliable paper.

---

## R6 — The Δ signature does not appear

**Risk.** H2 predicts ECD and LID dissociate on hallucinations. They may simply track each other.

**Fallbacks.** (a) The trajectory *shape* may still be informative even if the two scalar depths
coincide — fit a small model over the full `U_epi(l)` curve. (b) A negative result here is
publishable *if* S1/S2 established the measure's validity: "epistemic uncertainty is grounded in
training frequency but does **not** produce a depth dissociation" is a real finding about how
hallucination works.

---

## R7 — Engineering: numerical cancellation

**Risk.** `U_epi = H[E p] − E[H p]` is a small difference of two larger quantities. In float32 with
top-k truncation and a low-rank posterior, cancellation could dominate the signal — and would look
like a plausible but meaningless result rather than an obvious bug.

**Mitigation.** float64 for the decomposition; validate against brute-force Monte Carlo on small
models; unit tests with analytically known cases (e.g. a Dirichlet posterior with closed-form MI).
**Treat this as a first-class correctness requirement, not a detail.**

---

## R8 — Platform: ARM64 + Blackwell wheels

**Risk.** `aarch64` + `sm_121` breaks a dependency and consumes Phase 0.

**Mitigation.** Validate torch/CUDA in the first hour; copy the working configuration from the
existing venvs on this box; prefer forward hooks over heavyweight interpretability frameworks so the
dependency surface stays minimal.

---

## R9 — Disk exhaustion / disturbing the running job

**Risk.** 153 GB free, and naive activation caching or model downloads will exhaust it. Separately, a
careless run could OOM the GPU and kill the neighbouring `mechwriter` job.

**Mitigation.** Sufficient-statistics streaming (never store activations); 40 GB project cap;
preflight checks on free disk and free GPU memory; memory-fraction cap; resumable checkpoints. See
`05-compute-and-infra.md`.

---

## R10 — Confounds in S1

**Risk.** N-gram co-occurrence frequency correlates with entity popularity, string length,
tokenisation quality, and template naturalness. Any of these could drive `U_epi` instead of
knowledge.

**Mitigation.** Mixed-effects models with the confounds as covariates; matched-pair designs; and
crucially **S2, which removes the proxy entirely by controlling exposure directly.** S1 alone is
suggestive; S1 + S2 together are convincing.

---

## Decision gates

| Gate | After | Proceed if | Else |
|---|---|---|---|
| **G0** | Phase 0 | Tuned lens reproduces; trajectories differ qualitatively on the eyeball test | Debug; suspect pipeline |
| **G1** | S0 | H0 holds (non-degenerate, rank-stable) | **Stop.** Rethink the construction (R1) |
| **G2** | S1 | `U_epi` tracks frequency, `U_ale` does not | Retreat to the weaker "readability" claim (R2) |
| **G3** | S2 | Exposure-controlled result confirms S1 | Publish S1 with the confound caveat stated |
| **G4** | S6 | Δ adds incremental signal over `U_tot` | Pivot to trajectory-shape models (R6) |
| **G5** | S8 | Ablation moves `U_epi` **and** factuality together | Report as epiphenomenal — an honest negative |

**G1 and G2 are the gates that matter.** Everything downstream is contingent on them, and both are
reachable cheaply and early — by design.

### Outcomes on `pythia-410m` (recorded 2026-11-13)

| Gate | Outcome | Date | Where |
|---|---|---|---|
| **G0** | **Passed.** The ridge lens is below the logit lens at all 24 layers. The eyeball test did not support the epistemic reading | 2026-11-10 | Log, "2026-11-10 (later)" |
| **G1** | **Passed** on 49,152 held-out positions: rank correlation of `U_epi` with `U_ale` 0.47 to 0.76, rank stability 0.92 to 0.96. On the same positions disagreement goes with a *lower* loss of the model, the opposite of the prediction | 2026-11-10 | Log, third entry of that date |
| **G2** | **Failed** on 1,525 PopQA facts. With subject tokens held fixed, `U_epi` does not fall with frequency (median +0.08) and `U_ale` does. The test is weak: the model answers 6.9% of the facts | 2026-11-10 | Log, fourth entry of that date |
| **A4 gate** | **Failed** on `pythia-1.4b`: 10.1% of 1,979 facts correct (needed 15%), 4 informative relations (needed 5). The re-test on a larger model was not run | 2026-11-15 | Log, 2026-11-15 |
| **A4f** | Few-shot gate passed (16.2%, 8 relations); fit check passed; **verdict NOTHING**, robust to the registered exclusions. A2's positive association is substantially attenuated by the model-output covariates | 2026-11-15 | Log, 2026-11-15 (latest) |
| **G3–G5** | Not reached | — | — |

The "else" branch of G2 was taken: the programme fell back to the readability claim (R2). What
that claim came to is written up in [`12-negative-methods-note.md`](12-negative-methods-note.md).
