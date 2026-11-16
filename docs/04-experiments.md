# Experiment Specifications

> **Status of these specs (2026-11-13).** Run on `pythia-410m` only, each in a reduced form; the
> results are in [`12-negative-methods-note.md`](12-negative-methods-note.md) and the log.
>
> | Spec | Run as | Outcome |
> |---|---|---|
> | S0 | 49,152 positions of held-out natural text; the designed mix is still owed | G1 passed; the association with the model's loss has the opposite sign to the prediction |
> | S1 | 1,525 PopQA facts, exact subject counts in the Pile, rank correlations within relation | G2 failed; the test is uninformative by its own check |
> | S5 | One statement of the fact in the prompt (S5a), then five prompts on 454 unused facts (S5b); no `k`-shot curve | Verdict "neither"; disagreement follows the structure of the prompt |
> | S2–S4, S6–S10 | Not run | — |
> | A4 (S1 on `pythia-1.4b`) | Registered gate only, 1,979 facts | Gate failed: 10.1% correct; the lens part was not run (log, 2026-11-15) |
> | A4f (A4 with few-shot prompts) | Gate, K=16 lens at 4 layers, 949 facts in 8 relations | NOTHING, robust to copies, overlap and single relations (log, 2026-11-15 latest; note §3.8) |
>
> Not in this document: the error-flag tests that followed (A1 in
> [`11-artifacts.md`](11-artifacts.md)).

---

## The central problem this document solves

**There is no ground truth for "what a model does not know."** Essentially all LLM UQ work uses
*answer correctness* as a proxy for epistemic uncertainty. That proxy is broken: a wrong answer can
come from a knowledge gap (epistemic), from genuine ambiguity (aleatoric), or from decoding noise.
Optimising AUROC against correctness labels therefore rewards methods that conflate exactly what we
claim to separate.

**S1–S4 exist to replace that proxy with three independent anchors.** This is the methodological
contribution (N4) and the part of the programme least likely to be scooped.

---

## S0 — Decomposition non-degeneracy (gate for H0)

**Setup.** ~50k tokens spanning: factual completions, ambiguous continuations, nonsense entities,
code, arithmetic, translations, high- and low-frequency entities.

**Measure.** `U_epi(l)`, `U_ale(l)` at every layer. Spearman and Pearson correlation across tokens,
per layer.

**Pass:** ρ < 0.9 at the layers of interest (ideally < 0.7), and rank-stability of `U_epi` across
posterior constructions P1/P2/P4 with Spearman > 0.8.

**Why it matters:** if `U_epi` is just a monotone transform of `U_ale` (or of `U_tot`), the whole
framing is decorative. This is cheap and must run first.

---

## S1 — Pretraining-frequency anchor ⭐ *the key experiment*

**Idea.** For models with public pretraining corpora, *count how often a fact actually appeared*.
Epistemic uncertainty should decrease with count. Aleatoric should be indifferent to it.

**Setup.**
- Models: Pythia-{410m, 1.4b, 2.8b} (Pile), Apertus-8B, optionally OLMo-2 (Dolma).
- Facts: subject–relation–object triples (Wikidata-derived; LAMA/T-REx style templates).
- **Frequency estimation:** count subject–object co-occurrence in the pretraining corpus using an
  n-gram index over the corpus (infini-gram-style suffix-array index, or a local ElasticSearch/suffix
  array build over the Pile slice). Stratify into frequency deciles spanning ~0 to ~10⁵ occurrences.
- Control for confounds: entity string length, tokenisation, template, relation type, and **surface
  co-occurrence vs. genuine relational support**.

**Predictions.**
- `U_epi` at the retrieval band decreases monotonically in log-frequency.
- `ECD` shifts **earlier** with frequency.
- `U_ale` shows **no** systematic frequency trend.

**Analysis.** Mixed-effects regression with random effects for relation and entity;
report partial R² for frequency on `U_epi` vs on `U_ale`. The contrast between those two is the
result — not either alone.

**Why this is strong:** it validates the epistemic interpretation *without ever using correctness
labels*, breaking the circularity that afflicts the field. It is also the experiment most likely to
survive a determined reviewer.

**Risk:** n-gram co-occurrence is a noisy proxy for "the model learned this fact." Mitigated by S2,
which removes the proxy entirely.

---

## S2 — Controlled knowledge implantation ⭐ *the causal version of S1*

**Idea.** Stop estimating exposure — *set* it.

**Setup.**
- Base: Pythia-1.4b or Qwen3-1.7B-Base.
- Construct ~2000 synthetic facts about fictitious entities (no pretraining contamination possible).
- Continued pretraining with exposure counts `n ∈ {0, 1, 3, 10, 30, 100}`, balanced across relation
  types, mixed into a natural-text stream to avoid catastrophic drift.
- Freeze; train the lens posterior on **held-out generic text** (not the implantation data — else the
  lens absorbs the facts and the measurement is circular).

**Predictions.**
- `U_epi` decreases monotonically in `n`; `n=0` facts retain maximal `U_epi` **even when the model
  confidently emits a plausible wrong object** — the confident-hallucination case that motivates the
  whole project.
- `ECD` moves earlier as `n` grows.
- `U_ale` is flat in `n` but rises when the fact is deliberately made ambiguous (two valid objects
  implanted at equal frequency).

**This is the "Bayesian wind tunnel" for real LLMs** — the controlled-ground-truth setting that
2512.22471 built only for toy models and explicitly flagged as not yet connected to LLMs.

**Cost:** the most expensive single experiment (continued pretraining). Budget in
`05-compute-and-infra.md`. Use 1.4B, not 8B.

---

## S3 — Ambiguity anchor (the aleatoric side)

**Setup.** Prompts with genuinely multiple valid continuations: ambiguous coreference, underspecified
questions, list continuations, `"The number I'm thinking of is"`. Contrast with unambiguous factual
prompts matched for surface form and entity frequency.

**Prediction.** `U_ale` high, `U_epi` low — the model *knows* the distribution is broad. This is the
mirror image of confident hallucination and completes the 2×2.

### The money table (S1 × S3)

|                          | `U_epi` | `U_ale` |
|--------------------------|---------|---------|
| High-frequency fact      | low     | low     |
| Low/zero-frequency fact  | **high**| low     |
| Ambiguous prompt         | low     | **high**|
| Rare **and** ambiguous   | high    | high    |

**If the off-diagonal cells do not separate, the decomposition is vacuous.** Report this table
whatever it says.

---

## S4 — Task-projection test (vs. geometry baselines)

**Idea.** Distinguish our measure from raw activation-space atypicality (Mahalanobis, effective rank,
EigenScore).

**Setup.** Construct inputs that are *geometrically* atypical but *semantically* routine — unusual
formatting, rare-but-irrelevant tokens, odd whitespace/casing, code-switched preambles followed by a
trivial factual question.

**Prediction.** Geometry baselines spike; `U_epi` stays low, because the atypicality does not change
the vocabulary projection. Converse construction: semantically novel but geometrically ordinary
inputs → `U_epi` high, baselines flat.

**Why:** this is the experiment that shows we are measuring something *task-relevant*, not just
out-of-distribution-ness with extra steps. It is also the cleanest refutation of "isn't this just
Mahalanobis distance?", which is the reviewer's second question.

---

## S5 — In-context posterior contraction (H6)

**Setup.** `k`-shot prompts, `k = 0 … 64`, on tasks the model cannot have memorised (synthetic
mappings, novel classification schemes). Track `U_epi` vs `k`.

**Prediction.** `U_epi ∝ k^{-β}` with β ≈ 0.5–1, mirroring Bayesian posterior contraction; `U_ale`
plateaus at the task's intrinsic noise floor.

**Payoff.** Gives ICL-as-implicit-Bayesian-inference a *directly measurable internal signature*
rather than a behavioural analogy, and connects to the TabPFN result (2602.04596) in a setting where
the transformer was never trained to be a Bayes filter. Fit β; test whether it varies with model
scale.

---

## S6 — Hallucination detection (H2)

**Datasets.** TriviaQA, HaluEval, SQuAD 2.0 (unanswerable subset is especially valuable), HotpotQA,
MMLU, plus long-form generation with FActScore-style claim-level labels.

**Baselines (all must be run):** MSP, final-layer entropy, TriLens (per-layer entropy), HalluTracer
(supervised depth-aggregated truth probes), Semantic Entropy, Semantic Entropy Probes, P(True),
INSIDE/EigenScore, effective rank, Mahalanobis, BLL (2510.04108), activation/model noise injection
(2502.03799), and a LoRA ensemble (cost upper bound).

**Our variants.** `U_epi` at best layer; trajectory summary (AUC over depth); `ECD`; `Δ = ECD − LID`;
and a small model over the full trajectory.

**Critical analysis — do not skip.** Report **incremental** value: nested comparison of
`U_tot` alone vs `U_tot + Δ`, and compare both against TriLens and HalluTracer. A higher AUROC that
vanishes once total entropy or supervised depth probing is controlled for is not a finding. Report
the **confidently-wrong subset** separately, and stratify by dataset, answerability, and correctness;
the 2026 evaluation literature shows that uncertainty–hallucination association can vary sharply by
regime.

**Matched-cost protocol.** Semantic entropy and noise injection need multiple samples; the posterior
lens amortises training-time uncertainty into one model forward pass plus `K` cheap lens projections.
Report accuracy-vs-compute and wall-clock/VRAM, not just accuracy — the efficiency claim is part of
the contribution.

---

## S7 — Sublayer attribution (H3)

Split `ΔU_epi(l)` into attention and MLP shares via the additive residual decomposition
(`02-method.md` §6). Aggregate across a large token sample; produce a depth × sublayer heatmap of
epistemic vs aleatoric reduction. Cross-reference against known factual-recall layers from the
existing literature.

**Prediction.** Mid-network MLPs dominate epistemic reduction; attention dominates aleatoric shaping;
late layers do neither (detokenisation/calibration only).

---

## S8 — Causal validation (H4)

1. **Ablation.** Zero/mean-ablate the top-`m` epistemic-reducing MLP sublayers identified in S7.
   *Predict:* `U_epi` fails to collapse **and** factual accuracy drops, with the two effects
   correlated across facts.
2. **Patching.** Patch the residual stream at the retrieval band from a run where the fact is
   supplied in context, into a run where it is not. *Predict:* early epistemic collapse **and**
   corrected output.
3. **Specificity control.** Ablate layers matched for magnitude of activation change but *low*
   epistemic reduction. *Predict:* factual accuracy largely preserved.

**Control 3 is what makes this causal rather than correlational** — without it, any large
intervention degrades performance and the result is uninformative.

**Failure mode to report honestly:** if ablation moves `U_epi` but not factuality, our measure is
epiphenomenal — a real and publishable negative result.

---

## S9 — Calibration and decoding (H5)

**Methods.** Epistemic shrinkage decoding (ESD); conformal selective generation with `u_epi` as
nonconformity score.

**Baselines.** Untouched decoding, global temperature scaling, vector/Platt scaling, DoLa,
entropy-based abstention, SE-based abstention.

**Metrics.** ECE, adaptive ECE, NLL, Brier, AUARC, risk at fixed coverage (50/70/90%), empirical
conformal coverage vs nominal — **and task accuracy, which must not degrade.**

**Report the failure case too:** where does shrinkage hurt? Likely on tasks where the model is
correctly confident about rare facts. Characterising that is more useful than hiding it.

---

## S10 — Scaling and generality

`U_epi` behaviour across the Pythia ladder (70m → 2.8b) and across architectures (Qwen3, Gemma-3,
Apertus, gpt-oss-20b). Does ECD shift systematically with depth/scale? Does the frequency
relationship from S1 strengthen with scale?

**Also: across pretraining checkpoints.** Pythia's intermediate checkpoints let us watch `U_epi` for
a specific fact fall *as the model learns it during training*. That is a genuinely striking figure if
it works, and it is nearly free — the checkpoints already exist.

---

## Reporting standards

- Seeds: ≥5 for every trained component; report variance, not just means.
- All baselines run by us on identical data splits — never copy numbers across papers.
- Pre-register the S1/S2 predictions before running (write them into the repo with a timestamp).
- Publish negative results for H0–H6 explicitly.
- Release lens checkpoints, the fact-frequency index, and the synthetic-fact corpus.
