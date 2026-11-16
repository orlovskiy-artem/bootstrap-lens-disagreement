# One-Week Sprint Plan → arXiv preprint + workshop submission

**Target:** a 4–8 page workshop paper, on arXiv within 7 days of active sessions.
**Not** a main-conference paper — that remains the 4-month programme in `03-research-plan.md`.

---

## The scoping decision

A week buys **one headline result plus supporting evidence**, not a programme. The headline is chosen
to be the claim that is hardest for a competitor to replicate quickly (`01` §6, N4):

> **Epistemic uncertainty read from the residual stream is grounded in pretraining-corpus frequency,
> while aleatoric uncertainty is not.**

Everything else in the sprint exists to make that claim credible or to show it is useful.

### What infini-gram is, and why the project depends on it

[Infini-gram](https://arxiv.org/html/2401.17377v3) (AI2, 2024) is a suffix-array index over
pretraining corpora with a public API: it counts occurrences of any string in a corpus in ~60 ms.

The dependency is not incidental. The headline claim is that epistemic uncertainty is grounded in
something *other than* correctness labels — which requires **measuring how often the model actually
saw each fact**. Without a hosted index that means building a suffix array over ~800 GB, which is
precisely the week-scale-infeasible dependency. With it, S1 becomes an afternoon of cached API calls.

### Index availability (probed 2026-07-27)

| Index | Status |
|---|---|
| `v4_piletrain_llama` (full Pile) | ✅ 171,411 for "University of Oxford" |
| `v4_dolma-v1_7_llama` | ✅ 1,354,188 |
| `v4_dclm-baseline_llama` | ✅ 1,411,956 |
| `v4_rpj_llama_s4`, `v4_c4train_llama` | ✅ |
| **Dolma 3 / OLMo 3** (6 name variants probed) | ❌ **not indexed** |

*Caveat for the paper:* indexes are Llama-tokenized while Pythia uses GPT-NeoX. String counts are a
corpus property, so counting is unaffected, but this must be disclosed.

---

## Model choice: the exactness/modernity tension

**Pythia (2023) is dated** — GPT-NeoX, no GQA, 300 B tokens. The modern fully-open model is
[`allenai/Olmo-3-1025-7B`](https://hf.co/allenai/Olmo-3-1025-7B) (Sept 2025, `dolma3_mix-6T-1025`,
Apache 2.0, checkpoints released). But **Dolma 3 is not indexed**, and building an index over 6 T
tokens is impossible here (153 GB free disk vs multi-TB). Corpus-exact frequency and a modern model
do not currently coexist.

**Resolution: only S1 needs open data.** The Δ signature, detection, and calibration run on any
model. So Pythia constrains *one experiment*, not the roster.

| Tier | Models | Role | Frequency source |
|---|---|---|---|
| **A — exactness** | Pythia-{410m, 1.4b, 2.8b} | Instrument validation: does `U_epi` track *true* corpus frequency? | **Exact** (Pile index, corpus-matched) |
| **B — relevance** | `Olmo-3-1025-7B`; cached `Qwen3-1.7B-Base`, `gemma-3-4b` | Modern models carry the depth phenomena, detection, calibration | **Proxy** (DCLM / Dolma-1.7) or none needed |

Tier A being small and dated is acceptable — arguably *preferable*. The claim it supports is
"the signal tracks true corpus frequency", which needs exactness, not model quality, and small models
are cheap and ship ~150 intermediate checkpoints.

### The cross-corpus correlation check (Day 0, cheap, high value)

Tier B's proxy frequency needs justification. Query the same ~5 k entities across **all five**
indexes and measure rank correlation (~5 k × 5 × 60 ms ≈ minutes).

- **High Spearman (~0.9)** → entity frequency is a robust corpus-independent property; proxy counts
  are defensible, and the method extends to **closed-data models (Qwen3, Llama, Gemma)**. That
  converts the limitation into a contribution: frequency-grounded epistemic evaluation transfers
  across corpora.
- **Low Spearman** → proxy grounding is invalid; restrict the frequency claim to Tier A and say so.

Either way this is known on **Day 0** rather than Day 6, which is the entire point of running it
first.

### Cut list (do not negotiate these back in)

| Cut | Why |
|---|---|
| **S2 knowledge implantation** | 2–4 days of GPU alone. The single biggest cut; goes in Future Work |
| **Variational LoRA-lens (P2)** | Training loop to debug; closed-form suffices |
| **Laplace bridge** | Formula unverified; needs its own validation. Sample instead |
| **Everything above 7B** (32B OLMo, gpt-oss-20b) | One modern 7B (Tier B) plus the Pythia ladder carries the scaling claim |
| **Causal patching (S8)**, conformal, ICL contraction, SAE attribution | Paper 2/3 material |

---

## The key technical simplification: a closed-form lens

The real tuned lens is trained by SGD on a KL objective — `K` bootstrap members would mean `K`
training runs. Instead use a **ridge lens**: fit `A_l` to predict `h_L` from `h_l` by least squares,
then decode with the model's own `LN` and `W_U`. This is affine, like the tuned lens, but has a
**closed-form solution and a conjugate Gaussian posterior**, so ensemble members cost a linear solve
each rather than a training run.

**Pipeline:**
1. Stream activations; project onto top-`p` principal components (`p = 512`) — as BLL does with SVD.
2. Accumulate sufficient statistics `XᵀX`, `XᵀY` **per chunk** (~64 chunks). At `p=512` this is
   ~1 MB/layer/chunk → a few GB total, in RAM. Never store activations (decision D-04).
3. **Block-bootstrap the chunks** → `K=16` posterior members, each a cheap ridge solve.
4. Sample → `K` vocabulary distributions per layer per token → BALD decomposition on top-`k`.

**Why bootstrap rather than the analytic conjugate posterior as primary:** the conjugate
matrix-normal posterior has Kronecker structure, so predictive covariance is
`(hᵀΣh) · Ψ` — a *scalar* input-dependence times a fixed shape. That risks making `U_epi` a
near-deterministic function of one scalar, which would manufacture the degeneracy R1 warns about.
Bootstrap resampling breaks the Kronecker structure. **Run both and report the comparison** — it is a
genuine methodological finding either way.

**Validation requirement:** on Pythia-410m, confirm the ridge lens's decoded distributions track a
properly SGD-trained tuned lens. If they diverge badly, the framing must change from "posterior over
the tuned lens" to "posterior over an affine read-out" — still honest, slightly weaker.

---

## Day-by-day

Each day ends with a **go/no-go**. Sessions are Claude Code doing implementation; the user reviews
gates.

### Day 0 — Prep (~2 h, mostly unattended)
- venv; **validate torch on `aarch64`/`sm_121`** by copying the working config from
  `mechint-safety-intro-workshop/.venv` (risk R8 — the single most likely blocker).
- Download `pythia-{410m,1.4b,2.8b}` (~12 GB) and `Olmo-3-1025-7B` (~14 GB). Disk budget: 40 GB cap.
- Build the fact set: ~3–5k Wikidata subject–relation–object triples, LAMA/T-REx-style templates,
  spanning ~6 relation types.
- Pull infini-gram counts for every subject entity and full fact string, **across all five indexes**
  (network-bound, unattended, cache to disk).
- **Run the cross-corpus correlation check** — decides whether Tier B's proxy frequency is valid.

**Go/no-go:** torch does bf16 matmul on GPU; Pile counts span ≥4 orders of magnitude; cross-corpus
Spearman recorded (high → Tier B frequency claims are in; low → Tier A only, and the paper says so).

### Day 1 — Lens
Activation streaming + PCA + chunked sufficient statistics + ridge lens on Pythia-410m/1.4b.
Validate: decoded perplexity decreases monotonically with depth; logit lens visibly worse; ridge lens
≈ SGD tuned lens.

**Gate G0.** If perplexity does not decrease with depth, the pipeline is wrong — stop and debug.

### Day 2 — Posterior + decomposition
Block-bootstrap `K=16`; BALD split in **float64**; Monte-Carlo cross-check against a brute-force
estimate (risk R7 — catastrophic cancellation would look like a plausible result, not a bug).
Run **S0** on a broad prompt mix.

**Gate G1 (the real gate).** Require `ρ(U_epi, U_ale) < 0.9` and rank-stability across bootstrap vs
conjugate posterior. **If this fails, the honest move is to stop and report why** — see Fallbacks.

Also run the eyeball test: *"The capital of France is"* / *"The capital of Zqthar is"* /
*"He picked up the ___"*.

### Day 3 — S1 Tier A, the headline
Pythia-1.4b, **exact** Pile frequency: `U_epi`, `U_ale` vs log frequency, per layer. Mixed-effects
regression with random effects for relation and entity; covariates for string length, token count,
template. **Report partial R² of frequency on `U_epi` vs on `U_ale`** — the contrast is the result.

**Gate G2.** Frequency predicts `U_epi` and not `U_ale` → proceed. Otherwise → Fallback B.

### Day 4 — Modernity + usefulness
- S1 replicated on Pythia-410m and 2.8b (does the effect strengthen with scale?).
- **Tier B:** repeat S1 on `Olmo-3-1025-7B` with proxy frequency — *only if Day 0's cross-corpus
  check passed*. This is what answers "your result is about a 2023 model."
- **S6-mini:** TriviaQA hallucination detection on a **modern** model (Olmo-3-7B and/or cached
  Qwen3-1.7B — no open data needed here). Baselines, all run by us: MSP, final-layer entropy,
  **per-layer entropy (TriLens-style reimplementation)**, HalluTracer-style depth probes,
  noise injection, Mahalanobis, P(True). Use a compute-matched subset if every baseline cannot fit
  the one-week budget; do not silently omit the stronger 2026 comparators.

### Day 5 — Phenomenon + ablations
- ECD / LID / `Δ`; test whether `Δ` adds **incremental** signal over `U_tot` (nested comparison — a
  raw AUROC win that vanishes under control is not a finding). Compare the same split against
  TriLens and HalluTracer, and stratify the result by answerability/correctness regime.
- Ablations: top-`k`, `K`, PCA dim `p`, lens-training corpus.
- Stretch: **S4** task-projection test vs Mahalanobis — cheap, and it pre-empts the obvious
  "isn't this just an OOD score?" review.

### Day 6 — Figures + writing
Figure 1: three trajectories for a known vs unknown fact. Figure 2: `U_epi` vs Pile frequency with
`U_ale` flat (**the money figure**). Figure 3: scaling. Table 1: detection vs baselines.
Draft in full.

### Day 7 — Buffer
Reruns, seed variance (≥5 seeds), release lens checkpoints + fact set + counts, arXiv.

---

## Honest outcome distribution

| Outcome | Prob. | What ships |
|---|---|---|
| S1 works, detection competitive | ~45% | Workshop paper as designed |
| S1 works, detection unimpressive | ~20% | Still a paper — the grounding *is* the contribution (D-03) |
| **G1 fails** (degenerate decomposition) | ~20% | Fallback A |
| **G2 fails** (no frequency relation) | ~10% | Fallback B |
| Blocked on infra | ~5% | Slip a week |

**~65% chance of a submittable preprint in 7 days.** Anyone quoting higher is not accounting for
Day-1 pipeline debugging.

### Fallback A — the decomposition is degenerate
Pivot to a negative-results/analysis note: *"Posterior uncertainty over lens parameters does not
separate epistemic from aleatoric uncertainty in LLM residual streams — and here is why."* With the
frequency anchor in hand this is a genuinely useful contribution to a crowded field that mostly
publishes wins. Target an ICBINB-style venue — and note that
[Anatomy of Uncertainty](https://arxiv.org/html/2603.24967v1) (ICBINB @ ICLR 2026) argues precisely
that the 2-way dichotomy is inadequate, so this result would be *in conversation* with accepted work,
not orphaned.

### Fallback B — no frequency relation
Report S1 as a null result and lead on the detection/`Δ` phenomenon instead, with the null stated
prominently. Weaker paper, still honest, still publishable at a workshop.

**Both fallbacks ship something.** That is the point of gating early and cheaply.

---

## What is explicitly *not* claimed in a one-week paper

- No causal validation → cannot claim `U_epi` is mechanistically load-bearing. Say so.
- No knowledge implantation → S1 remains correlational, with the confounds of R10. Say so.
- Nothing above 7B → scaling claims are limited to the Pythia ladder plus one modern 7B.
- Tier B frequency is a **proxy** (Dolma 3 is unindexed), justified by cross-corpus correlation rather
  than measured directly. Only Tier A is corpus-exact. Say which is which in every figure caption.
- Lens-uncertainty vs model-uncertainty (R2) is **argued from the frequency anchor, not proven**.

Stating these plainly in a Limitations section is what makes a fast paper respectable rather than
thin — and it is also the defence against the reviewer who has read `01` §1 and knows BLL exists.

---

## Division of labour

**Claude Code:** implementation, pipeline, experiment runs, baseline reimplementation, figures,
first draft.
**User:** decisions at gates G0/G1/G2, the naming call (D-01), judgement on fallbacks, final
scientific claims, submission.

**TriLens was read in full on 2026-09-09. Before Day 3, read HalluTracer (2608.16353), noise
injection (2502.03799), and effective-rank UQ (2510.08389) in full** — these are now the highest
remaining contamination risks in `01` §7. A week-long sprint has no slack to discover on Day 6
that the headline is taken.
