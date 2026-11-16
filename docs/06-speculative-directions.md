# Speculative Directions

Ideas beyond the core programme, ordered roughly by (payoff × tractability). The core programme
(`03-research-plan.md`) is deliberately conservative; this document is where the ambition lives.
Each entry states the idea, why it might work, and the first experiment that would test it.

---

## D1 — Attributing epistemic uncertainty to interpretable features ⭐ *highest payoff*

**Idea.** Currently `U_epi` is a scalar: *how much* the model doesn't know. Compose the Bayesian lens
with a sparse autoencoder (SAE) over the residual stream to answer *what* it doesn't know.

Decompose `h_l = Σ_j a_j f_j` over SAE features, then propagate the lens posterior to attribute
epistemic uncertainty to individual features — e.g. by the gradient of `U_epi` w.r.t. each feature
coefficient, or by ablating features and measuring `ΔU_epi`.

**Why it might work.** `U_epi` is a smooth function of `h`, so gradient attribution is well-defined.
And there is a locally-cached asset for this: `bluelightai/clt-qwen3-0.6b-base-20k` (a cross-layer
transcoder for Qwen3-0.6B-Base, which is also cached) — Phase 0's debug model is *already* covered by
a feature decomposition.

**Payoff.** Turns uncertainty quantification into an interpretability instrument: *"the model is
uncertain, and specifically it is uncertain about the `[chemical compound]` feature."* This is the
kind of result that makes the whole framing matter beyond a score, and it is a natural Paper 2 or 3.

**First experiment.** On Qwen3-0.6B-Base with the cached transcoder: rank SAE features by their
contribution to `U_epi` on prompts about rare vs common entities. Check whether the top features are
semantically coherent and entity-related.

---

## D2 — Unlearning verification ⭐ *high practical value, timely*

**Idea.** Machine unlearning has a notorious evaluation problem: did the model *forget*, or did it
learn to *suppress the output*? These are behaviourally similar and legally very different.

**Prediction.** Genuine forgetting should *raise* `U_epi` at the retrieval band — the knowledge is
gone, so posterior lenses disagree. Output suppression should leave `U_epi` **low** (the model still
knows) while the final-layer distribution is reshaped by late layers. The `ECD`/`LID` machinery
distinguishes these directly.

**Why this is well-posed.** S2's implantation protocol gives exact ground truth: implant facts, then
unlearn them by different methods, and check which methods actually raise `U_epi`.

**Payoff.** A genuine diagnostic for a field that badly lacks one, with regulatory relevance. Notably
the BLL authors already cite unlearning work — this is adjacent to active interest.

---

## D3 — Epistemic-gated retrieval (RAG triggering)

**Idea.** Trigger retrieval when `U_epi` is high at the retrieval band — *before* generation
completes, at the moment the model would otherwise fabricate.

**Advantage over confidence-based gating.** Output confidence is the wrong signal precisely in the
confident-hallucination case. `U_epi` is high there by construction. And because the signal is
available mid-forward-pass, retrieval can be triggered token-by-token rather than post-hoc.

**First experiment.** On a QA set stratified by entity frequency, compare retrieval triggered by
`U_epi` vs by MSP vs always-retrieve, at matched retrieval budget. Metric: accuracy per retrieval
call.

---

## D4 — Epistemic uncertainty across reasoning chains

**Idea.** Track `U_epi` across chain-of-thought steps. The "spiral of hallucination" — early errors
compounding through a reasoning chain — should show as monotonically rising epistemic uncertainty
after the first ungrounded step.

**Payoff.** Early-warning signal for reasoning failure, and a possible intervention: backtrack or
resample the step at which `U_epi` first jumps. Directly relevant to agentic reliability.

**First experiment.** GSM8K/MATH with labelled step-level correctness; test whether the `U_epi` jump
localises the first wrong step better than token confidence does.

---

## D5 — Watching a fact being learned

**Idea.** Pythia publishes ~150 intermediate pretraining checkpoints. Track `U_epi` for specific
facts *across training time*, not just across depth.

**Prediction.** `U_epi` for a given fact falls sharply at the checkpoint where the fact is acquired,
and the acquisition step correlates with corpus frequency. Combined with S1's frequency stratification,
this yields a **two-dimensional picture — depth × training time — of knowledge acquisition.**

**Why it is attractive.** The checkpoints already exist; this is nearly free once the S1 pipeline
works. And "epistemic uncertainty collapsing at the moment of learning" is a memorable figure.

**Caveat.** The lens must be retrained per checkpoint (the residual basis drifts), which multiplies
cost — use the closed-form P1/P3 lenses, which are minutes each.

---

## D6 — Cross-model epistemic transfer

**Idea.** Does a lens posterior trained on model A yield useful epistemic signals for model B (same
tokenizer family, e.g. Qwen3-0.6B → Qwen3-8B)?

**Why it matters.** If yes, cheap monitoring: run a small model's lens to predict a large model's
knowledge gaps. If no, that itself says the epistemic signal is genuinely model-specific — which
strengthens the claim that we are measuring the model's knowledge rather than generic text
statistics.

**Either outcome is informative**, which makes this an efficient experiment.

---

## D7 — Epistemic uncertainty as a training signal

**Idea.** Use `U_epi` to curate data: preferentially train on documents where the model has high
epistemic uncertainty (it doesn't know) but low aleatoric uncertainty (the content is actually
determinate). This is active learning with a principled acquisition function — the classic BALD
criterion, now computable for LLM pretraining.

**Why it might work.** BALD is the standard acquisition function in Bayesian active learning; we have
just made it computable at scale for language models at ~7% overhead.

**Risk.** Expensive to evaluate properly (requires actual pretraining runs), so this is a
later-stage direction. Start at small scale (Pythia-160m) where a full training run is affordable.

---

## D8 — Depth-adaptive computation

**Idea.** Exit early when `U_epi` has collapsed and `U_ale` is low — the model is done deliberating.
Continue (or escalate to a larger model) when `U_epi` remains high.

**Distinction from existing early-exit.** Conventional early exit uses *confidence*, which exits
early exactly on confident hallucinations — the worst case. Exiting on **epistemic collapse** is the
principled criterion: stop when the belief has stabilised, not when the output looks confident.

**Payoff.** A rare case where interpretability yields a straightforward efficiency win, plus a
natural cascade/routing policy for small→large model systems.

---

## D9 — Epistemic uncertainty of the *lens* as a probe-reliability metric

**Idea.** Turn R2 (the conceptual liability) into a contribution. The interpretability field trains
probes everywhere and rarely reports uncertainty over them. A posterior over probes gives error bars
on interpretability claims — "this direction encodes X, ±this much."

**Payoff.** A methodological note applicable well beyond this project. Modest but cheap, and it
converts our main weakness into a positive result.

**First evidence (2026-11-10).** Lens disagreement predicts the lens's reading error on held-out
text. Recorded as A1 in [`11-artifacts.md`](11-artifacts.md).

---

## D10 — Multi-token / semantic-level epistemic uncertainty

**Idea.** Everything above is next-token. Real epistemic uncertainty is about *propositions*.
Lift the decomposition to sequence level by propagating the lens posterior through multi-step rollout,
or by combining it with semantic clustering (as semantic entropy does) — but where the *epistemic*
component alone is clustered.

**Why it is hard, and worth it.** Rolling a posterior forward through autoregressive decoding
compounds approximations quickly. But "semantic epistemic entropy" — the semantically-clustered
epistemic component — is a natural and currently missing object, and would connect our work directly
to the strongest baseline in the field.

---

## D11 — Testing whether the residual stream really is a Bayesian filter

**Idea.** The strongest form of the *Bayesian Geometry* thesis (2512.22471) is that the residual
stream performs sequential Bayesian updating. That was verified only in toy settings with known
posteriors. With the Bayesian lens we can test it at scale:

- Does `KL(p_{l+1} ‖ p_l)` behave like a Bayesian information gain (non-negative on average,
  decreasing with depth as the posterior concentrates)?
- Construct LLM tasks with *analytically known* posteriors (in-context Bernoulli/Gaussian estimation,
  as in *The Shape of Beliefs*) and compare `p̄_l` to the true posterior at each depth.
- Does the model's implicit prior, read off at layer 0, match the training-corpus base rate?

**Payoff.** This is the bridge from toy models to real LLMs that the *Bayesian Geometry* authors
explicitly leave open, and it would be a strong standalone result: **a quantitative measurement of
how Bayesian a real LLM's depth-wise computation actually is.**

---

## D12 — GP wind tunnel: steering variance, tested by update gain *(parked — low priority)*

**Status.** Recorded 2026-11-10. **Parked.** The model here is not a language model, so this is
supporting evidence at best. Revisit only if a reviewer-proof oracle for the decomposition is needed
(D-13) and S2 proves too expensive or too noisy.

**Idea.** Train a small transformer from scratch on in-context Gaussian-process regression. Each
training sequence is `x₁, y₁, x₂, y₂, …, xₙ, ?`, generated on the fly:

- draw a function `f` from a GP prior (smooth kernel, random length scale);
- draw a noise level `σ` **per sequence**, so both uncertainty terms vary;
- draw inputs `xᵢ`, set `yᵢ = f(xᵢ) + noise`.

The model predicts each `yᵢ` from the preceding pairs. Bin `y` so the loss is ordinary cross-entropy
and the lens decodes to bins exactly as it decodes to tokens. The kernel, length scale and noise
level are never given; the model must infer them in context.

**Why it gives ground truth.** The loss-minimising predictor is the exact Bayesian posterior
predictive, which is closed-form for every sequence. So both terms are known exactly: the posterior
variance of the function `v` (epistemic) and the noise variance `σ²` (aleatoric).

**The test.** For a new observation `y` at a point with posterior mean `m`:

```
m' = m + v / (v + σ²) · (y − m)
```

The two terms move the gain in **opposite directions**, which gives a double dissociation with exact
quantitative predictions:

- steer **epistemic** variance up → the model should update *more* on the next observation;
- steer **aleatoric** variance up → the model should update *less*.

**Experiment.**

1. Locate where `v` and `σ²` are represented per layer; check lens `U_epi` / `U_ale` against the
   exact values.
2. Steer each and measure whether the next update follows the implied gain.
3. Optional: repeat on a pretrained LLM doing in-context numeric regression. This is the weak link —
   numbers split into several tokens and the fit to a true GP posterior is only approximate.

**Relation to D11.** D11 compares `p̄_l` with analytic posteriors on tasks given to a real LLM. D12 is
the trained-from-scratch version, and adds a causal (steering) test instead of a comparison.

**Nearest prior art** — all `[SNIP]`, from a web search on 2026-11-10; no full texts read:

- arXiv 2605.08475 — GPT-2-style models trained on GP tasks align with kernel ridge regression across
  depth (prediction; no steering reported in the abstract).
- arXiv 2605.26713 — construction proof that a transformer can compute the GP posterior predictive
  mean and variance.
- arXiv 2602.02315 (*The Shape of Beliefs*) — mean and standard-deviation manifolds in Llama-3.2,
  with interventions. **Read in full first:** if it already tests update gain under intervention,
  the novelty here shrinks to the epistemic/aleatoric dissociation.
- Setup follows prior-data fitted networks (Müller et al. 2022) and in-context function learning
  (Garg et al. 2022) — recalled, not re-checked.

No paper was found that steers variance in a trained model and tests the gain. That is a search
result, not proof of absence.

**Cost.** Small: a few layers, one-dimensional inputs, no stored data.

**Why parked.** It says nothing by itself about token production in a language model. The
language-model analogue is steering `U_epi` / `U_ale` directly on a pretrained LM, with S2 standing
in for the oracle (not yet written up in these docs).

---

## D13 — Steering epistemic and aleatoric uncertainty separately *(promoted — current focus)*

**Status.** Recorded 2026-11-10 and promoted to a full proposal:
[`10-epistemic-steering-proposal.md`](10-epistemic-steering-proposal.md) (experiment S11).

**Idea.** `U_epi` and `U_ale` are differentiable functions of the residual stream. Derive two
steering directions from the lens posterior — no labels — and push the residual stream along each.

**Prediction.** At matched effect on the output distribution, the epistemic direction moves
abstention and responsiveness to in-context evidence; the aleatoric direction moves the spread over
valid answers and leaves the other two unchanged. Lowering epistemic uncertainty on a fictitious
entity produces confident fabrication.

**Why it matters.** It is the causal test of R2: if the model's behaviour follows lens-derived
directions, lens uncertainty is being read by the model. If nothing moves, R2 is answered in the
negative, cheaply.

**What is not new.** Flipping a model between abstaining and hallucinating with a supervised
direction is published. The open parts are the label-free derivation and the aleatoric arm.

---

## D14 — Implanted facts: dose-response and the exchange rate with in-context evidence

**Status.** Recorded 2026-11-10. Not scheduled. Extends S2; natural second half of D13.

**Idea.** Run S2 (facts about fictitious entities, exposure count set per fact) and add two things:

1. **A behavioural outcome — gain.** Show `k` in-context statements asserting a different object and
   measure how far the answer's log-odds move per statement.
2. **An exchange rate.** Fit how many training exposures one in-context statement is worth.

**Fact design** — exposure count × ambiguity, all in one continued-pretraining run:

| | One object | Two objects at equal frequency |
|---|---|---|
| **Few exposures** | high epistemic, low aleatoric | high both |
| **Many exposures** | low both | low epistemic, high aleatoric |

**Predictions.**

- Gain falls with exposure count.
- Output entropy cannot separate "few exposures" from "many exposures, two objects"; `U_epi` can.
- For categorical facts, gain depends on how much evidence the model has, not on how ambiguous the
  fact is. So `U_epi` should predict gain and `U_ale` should not. (In the GP toy model of D12 noise
  enters the gain directly; that opposite-sign prediction does **not** carry over.)

**Merge with D13.** Use the same facts and the same gain outcome for steering. The implantation
curve then calibrates steering in **units of training exposures** ("this steering strength is worth
removing 20 exposures"). Proposed paper order: set → read → behave → move.

**Safety extension.** Unlearn the implanted facts by two methods and test which one returns
`U_epi` and gain to the zero-exposure level. That separates forgetting from suppression and absorbs
D2. Also relevant to data poisoning (how many documents make a belief stick) and prompt injection
(when a model should resist misleading context).

**Nearest prior art** — all `[SNIP]`, web search 2026-11-10:

- arXiv 2510.17941 (*Believe It or Not*, Anthropic) — scores implanted beliefs by generalisation,
  resistance to challenge and probe similarity. No exposure-count dose-response in the summaries.
- arXiv 2510.26829 (*Layer of Truth*) — few exposures to false facts shift internal representations
  under continual-pretraining poisoning. **Read in full first:** it may cover the dose side.
- arXiv 2609.24238, arXiv 2310.15910 — entity frequency predicts whether a model follows context or
  memory.
- arXiv 2503.15888 (CK-PLUG), 2410.15999 (SpARE), 2503.10996 (JUICE) — steering between context and
  memory; none gated by an internal epistemic measure in the snippets.

No count-based exchange rate between training exposures and in-context statements was found.

**Cost.** Dominated by the S2 run (2–4 days in [`05-compute-and-infra.md`](05-compute-and-infra.md)).
Full fine-tuning of a 1.4B model probably exceeds the 15% memory cap in `guard.py`; check before
launching.

---

## Ranking for a second researcher / spare cycles

If someone has bandwidth beyond the core plan, take them in this order:

1. **D1** (SAE attribution) — highest payoff, and the assets are already cached locally.
2. **D5** (checkpoints) — nearly free once S1 works, memorable result.
3. **D2** (unlearning) — high practical value, S2 supplies ground truth.
4. **D11** (Bayesian filter test) — the most intellectually satisfying, moderate cost.
5. **D3 / D4** — application-facing, good for a follow-up paper.

**D12** (GP wind tunnel) is parked: recorded for completeness, not scheduled.

**D13** (steering) is no longer speculative — it is the current focus, see
[`10-epistemic-steering-proposal.md`](10-epistemic-steering-proposal.md). **D14** (implantation
dose-response and exchange rate) is its natural second half and comes next if D13 passes gate G7.
