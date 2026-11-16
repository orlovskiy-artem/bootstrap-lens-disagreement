# Related Work & Novelty Audit

**Purpose of this document:** establish, honestly and specifically, what is already published as of
**9 September 2026**, and what remains genuinely open. Novelty claims are worthless unless the nearest prior
work is characterised precisely — so the nearest neighbours are described in detail, including the
ways in which they *already do* parts of what we propose.

**Verification status legend:**
- `[READ]` — full text read directly (PDF fetched and inspected).
- `[ABS]` — abstract / landing page fetched.
- `[SNIP]` — surfaced via search snippets only. **Must be verified before any submission.**

---

## 1. The nearest neighbour, and why the name is already taken

### `[READ]` Dakhmouche, Letellier & Gorji — *Can Linear Probes Measure LLM Uncertainty?* (arXiv 2510.04108, NeurIPS 2025 Workshop on Mathematical Foundations of Uncertainty-Aware Decision-Making)

**This paper already introduces something called the "Bayesian Linear Lens" (BLL).** We must not
pretend otherwise. What it actually does, having read it in full:

- For each layer `l` and each neuron `i`, it models the *centred activation increment*
  `y^(l,i) = h^(l,i) − h^(l−1,i)` as an affine function of the previous layer's (SVD-truncated)
  hidden state, with a Gaussian prior on the weights (Bayesian ridge, hyperparameters by marginal
  likelihood / MacKay).
- Critically, it fits **two separate posteriors**: one on training examples where the LLM answered
  **correctly** (`u=1`), one where it answered **incorrectly** (`u=0`).
- The posterior log-likelihoods `−log p(y^(l,i) | h^(l−1), u)` and the log-likelihood ratio
  `log[p(·|u=1)/p(·|u=0)]` are used as **features**, fed to a sparse (Elastic-Net) logistic
  regression that predicts whether the LLM was correct.
- Evaluation: AUROC on MMLU (multiple choice) and TriviaQA. Models: Llama-3.1-8B-Instruct,
  Qwen3-8B, Ministral-8B, SmolLM3-3B.

**What BLL is NOT — and this is where the space remains open:**

| Property | BLL | What we propose |
|---|---|---|
| Decodes to vocabulary? | **No.** Never projects through `W_U`. Despite "Lens", it is not a lens in the Belrose sense — it predicts activations from activations. | Yes — posterior over *translators to the vocabulary simplex*. |
| Requires correctness labels? | **Yes**, structurally — the whole method is two class-conditional posteriors. It is a supervised hallucination *detector*. | No. Unsupervised; the posterior is fit on plain text by KL-matching the final layer, exactly as the tuned lens is. |
| Epistemic/aleatoric decomposition? | **No.** The dichotomy appears only in the background figure (Fig. 1); the paper explicitly scopes itself to "factual UQ" and computes no decomposition. | Yes — BALD/mutual-information split computed *at every layer*. |
| Depth trajectory as an object of study? | No — layers are a feature bank to be pooled by sparse regression. | Yes — the trajectory `U_epi(l)` is the central object. |
| Inference-time intervention? | **No.** Reports AUROC; ECE only post-hoc via isotonic regression in an appendix. No decoding change, no abstention policy. | Yes — epistemic shrinkage decoding, conformal abstention. |
| Causal/mechanistic validation? | No. | Yes — activation patching and sublayer attribution. |

**Their own reported weakness** (§4.2, quoted): *"Compared to the raw hidden states baseline, the
Bayesian Linear Lens only allow small improvements."* On Llama-3.1-8B the gain over max-softmax is
not significant (0.8119 vs 0.8089). The headline gains come from Qwen3-8B, where the MSP baseline is
anomalously weak (0.6498).

**Consequence for us — two hard constraints:**
1. **Rename.** "Bayesian Linear Lens" is taken. Use **"Bayesian Lens"** only if we consistently
   distinguish it, or better, adopt a distinct name — see `03-research-plan.md` §Naming. Candidates:
   *Posterior Lens*, *Epistemic Lens*, *Belief Lens*.
2. **Cite it as the closest prior work and beat it as a baseline.** It is directly comparable on
   MMLU/TriviaQA AUROC. If we cannot beat it, we do not have a paper.

---

## 2. The lens lineage

### `[READ]` Belrose et al. — *Eliciting Latent Predictions from Transformers with the Tuned Lens* (arXiv 2303.08112)
Trains an affine probe ("translator") per block of a frozen model so every hidden state decodes to a
vocabulary distribution. More reliable and less biased than the logit lens. Explicitly notes the
tuned lens has been used to analyse "example difficulty" and "epistemic uncertainty in prediction
trajectories" — but **qualitatively**. The translator is a **point estimate**; there is no posterior,
no decomposition, no uncertainty over the lens itself.

**This is the single sentence our whole programme turns on: the tuned lens is a maximum-likelihood
point estimate, and nobody has put a posterior on it.**

*Tag raised to `[READ]` on 2026-11-14.* The PDF of v6 (25 pages) was fetched, its text
extracted, and appendices A–E read here in that text; figures were not inspected. The quotes
below were checked against the same text. Appendices: A further evaluation (a lens transferred
from LLaMA-13B to Vicuna-13B, perplexities for GPT-2, GPT-Neo and OPT), B qualitative examples
and logit-lens pathologies, C iterative inference (residuals align with the negative gradient;
layer deletion), D mean ablation, E static interpretability analysis and model editing. In the
whole text the words "ensemble", "posterior", "Bayesian", "uncertain", "epistemic" and
"disagree" occur nowhere outside the reference list; "bootstrap" occurs once, for confidence
intervals. Details in §8.

*Main text checked 2026-11-12* (HTML of v6, dated 11 Nov 2025, fetched and quoted by a
sub-agent):
- **Objective and form.** "We train the translators to minimize KL between the tuned lens logits
  and the final layer logits" (§3). An affine map per layer, initialised to the identity.
- **Recipe (§3).** SGD with Nesterov momentum, "a linear learning rate decay schedule over 250
  training steps", base learning rate 1.0, gradients clipped to norm 1, "a total batch size of
  2^18 tokens per optimizer step", weight decay 10^-3.
- **Its own warning.** v6 says "all of the tuned lenses trained and evaluated in the earlier
  versions of this paper were severely undertrained" and that Muon in place of SGD "dramatically
  accelerates training". Any lens we train with a short SGD schedule inherits this problem.
- **Pythia.** 160M, 410M and 12B appear in the main text.
- **Nothing on our question in the part read:** no ensemble or bootstrap of translators, no
  uncertainty over the translator, and KL to the final layer is a training loss and a bias
  measure, not a per-input error signal. Hidden-state norms appear only as something to control
  for ("To control for varying hidden state norms, we measure the Frobenius cosine similarity").

### `[READ]` TriLens — *Per-Layer Logit-Lens Entropy for White-Box Hallucination Detection* ([arXiv 2606.01033](https://arxiv.org/html/2606.01033v1), June 2026)
The closest total-uncertainty lens baseline. It applies the model's final normalization and
unembedding separately to every layer's MHSA write, FFN write, and residual stream, records their
three Shannon entropies, and feeds the resulting `3L` vector to a supervised linear or MLP detector.
Models: Llama 3, Qwen 2.5, Gemma 2. Datasets: HaluEval, SQuAD 2.0, HotpotQA, TriviaQA. It reports an
average `+12.1` AUROC over ICR Probe in its matched main grid and stronger cross-dataset transfer;
module ablations show all three readouts add signal. These are author-reported results, not reproduced
here.

**Why it does not pre-empt us — and this is the crisp technical argument:** per-layer entropy is
`H[p_l]`, i.e. **total** uncertainty. Our decomposition says
`H[p̄_l] = I[y;θ_l|h] + E_θ H[p_l^θ]`. TriLens measures only the left-hand side and therefore
*cannot see* the epistemic/aleatoric dissociation that is our central hypothesis (H2). A confidently
hallucinating model can have **low** total entropy, so TriLens can miss exactly the case that matters
most. We predict, and must test, that epistemic MI separates cases that per-layer entropy conflates.
TriLens also makes **module-specific entropy trajectories non-novel**. It remains a mandatory
baseline, now alongside HalluTracer.

### `[ABS]` HalluTracer — *Hallucination Detection via Depth-Averaging Truth Signals* ([arXiv 2608.16353](https://arxiv.org/abs/2608.16353), August 2026)
Learns a supervised truthfulness projection at the answer-onset position for every layer, producing a
truth-logit trajectory whose depth average drives a logistic detector. The paper argues that weakly
correlated per-layer signals make uniform depth averaging near-optimal and reports gains over matched
white-box baselines across six open models and five benchmarks.

**Novelty consequence:** neither using all layers, aggregating a trajectory, nor pre-decoding
hallucination detection is new. HalluTracer still does **not** place a posterior over a vocabulary
lens, decompose uncertainty, define epistemic-collapse depth, or compare that depth with prediction
lock-in. It is the strongest supervised depth baseline for N3.

### `[ABS]` Wang et al. — *Same Attention, Different Truths: Put Logit-Lens over Visual Attention to Detect and Mitigate LVLM Object Hallucination* ([arXiv 2608.07302](https://arxiv.org/abs/2608.07302), August 2026)
Decodes high-attention visual regions with a logit lens and distinguishes two mechanisms: visual
uncertainty and contextual-prior hallucination. This is an LVLM study rather than a decoder-only
language-model uncertainty decomposition, but it makes broad claims about using logit-lens evidence
to distinguish uncertainty sources unsafe. Cite as cross-modal related work, not a direct baseline.

### `[SNIP]` IG-Lens (2606.29693), SemRF (2606.32022), QLens (2510.11963)
Other 2026 lens variants — additive attribution across layers via integrated gradients, semantic
reference frames for residual dynamics, quantum-flavoured perspective. None is Bayesian; none
decomposes uncertainty. **Verify before submission** — the lens space is crowding fast.

---

## 3. Bayesian structure in transformers

### `[ABS]` Liu et al. — *Enhancing Hallucination Detection through Noise Injection* ([arXiv 2502.03799](https://arxiv.org/abs/2502.03799), ICLR 2026)
Perturbs selected model parameters or, equivalently, hidden activations during repeated generation to
induce a surrogate model distribution. Output variability under perturbation is treated as Bayesian
model uncertainty and combined with token-sampling variability; the authors report improved
hallucination detection across reasoning and knowledge QA.

This is a consequential omission from the July audit. It predates this project and means that
**Bayesian-style epistemic perturbation for hallucination detection is not new**. It does not decode
intermediate states through a posterior lens, compute layerwise BALD, or define ECD. It should be a
compute-matched model-posterior comparator and an ablation for the lens-vs-model caveat.

### `[ABS]` UAT-Lite — *Inference-Time Uncertainty-Aware Attention for Pretrained Transformers* ([arXiv 2602.02952](https://arxiv.org/abs/2602.02952), February 2026)
Uses MC dropout to estimate token-level epistemic variability, modulates attention at inference time,
and reports a diagnostic layerwise variance attribution. Its experiments are on encoder-based BERT
classifiers and its uncertainty signal is not a vocabulary-space posterior or BALD trajectory.
Nevertheless, generic claims to layerwise uncertainty attribution or uncertainty-aware inference are
already occupied.

### `[ABS]` *The Bayesian Geometry of Transformer Attention* (arXiv 2512.22471)
Strong conceptual ally, not a competitor. Uses "Bayesian wind tunnels" — synthetic tasks (bijection
elimination, HMM state tracking) with **analytically known ground-truth posteriors**. Finds small
transformers reproduce Bayesian posteriors to 1e-3–1e-4 bits; the residual stream is the "belief
substrate"; FFNs perform the bulk of the belief update; attention does content-addressable routing;
representations of low-uncertainty states form a manifold parameterised by posterior entropy ("value
manifold unfurling").

**The gap they leave, in their own framing:** the work is on *small, verifiable systems*, and they
explicitly gesture at connecting these to large language models. There is **no per-token uncertainty
estimation and no inference-time calibration**. We attack precisely that gap: take the "residual
stream as belief substrate" thesis and build a *practical, scalable estimator* for real LLMs, then
use it.

### `[ABS]` *Uncertainty Decomposition for Bayes-Filtered Transformers via Bayesian Predictive Inference* (arXiv 2602.04596)
Predictive CLT for in-context learners; decomposes epistemic/aleatoric for **TabPFN** on **tabular**
data. Epistemic shrinks with context length, peaks in sparsely observed regions; aleatoric dominates
at decision boundaries. Different modality, different architecture role (meta-learned prior
predictive, not pretrained LM), and no internal/layerwise analysis — it treats the transformer as a
black box producing a predictive distribution. Relevant as **theoretical scaffolding** for our
in-context posterior-contraction experiment (S5), not as a competitor.

### `[SNIP]` *The Shape of Beliefs* (arXiv 2602.02315)
Llama-3.2-1B fed numeric sequences from `N(μ,σ)`; shows beliefs live on curved manifolds, not linear
directions; "linear field probes"; geometry-aware steering. Explicitly **no calibration and no
uncertainty decomposition**, and confined to numerical settings.

**Important warning for our method design:** this paper argues linear probes are "often inadequate
abstractions" for belief encoding. Our lens is affine. We must treat this as a live risk — see
`07-risks.md` R3 — and test nonlinear translators as an ablation.

---

## 4. LLM uncertainty quantification (the crowded field)

- `[ABS]` **A Unified Risk View of Uncertainty** ([arXiv 2608.05995](https://arxiv.org/abs/2608.05995))
  defines uncertainty as pointwise posterior risk and introduces semi-synthetic benchmarks with
  computable oracle epistemic and aleatoric targets. It is not LLM-specific, but directly raises the
  standard for N4: correlations with OOD, correctness, or frequency are insufficient without a
  known-generative-process validation showing what the proposed decomposition recovers.
- `[ABS]` **Evaluating the Relevance of Uncertainty Estimators for LLM Hallucination**
  ([arXiv 2605.27016](https://arxiv.org/abs/2605.27016)) reports that uncertainty–hallucination
  association is highly variable and often weak across models and hallucination regimes. H2 must be
  stratified by intrinsic/extrinsic/ambiguity/reasoning failure and evaluated for incremental signal,
  not assumed from a pooled AUROC.
- `[ABS]` **Understanding Why Language Models Hallucinate: Testing Reasoning Against Priors**
  ([arXiv 2607.00447](https://arxiv.org/abs/2607.00447)) introduces TrapQA and shows that errors can
  arise from biased latent inference despite the relevant knowledge being present. This is a useful
  adversarial condition for N4: “incorrect” cannot automatically be labeled “knowledge gap.”
- `[ABS]` **SpanUQ** ([arXiv 2607.05721](https://arxiv.org/abs/2607.05721)) distils multi-sample
  uncertainty labels into a supervised, single-pass hidden-state probe at semantic-span granularity.
  It does not work across depth or provide an epistemic/aleatoric split, but is relevant to N6's
  efficiency comparison and to any eventual extension beyond next-token factual completion.
- `[SNIP]` **Semantic Entropy** (Farquhar et al., *Nature* 630, 2024) and **Semantic Entropy Probes**
  (arXiv 2406.15927) — cluster sampled generations by meaning, take entropy over clusters; SEPs
  approximate this from hidden states of a *single* generation. Key baseline. Requires sampling
  (SE) or supervised probe training (SEP).
- `[SNIP]` **P(True)** (Kadavath et al., arXiv 2207.05221) — self-evaluation. Standard baseline.
- `[SNIP]` **INSIDE / EigenScore** and **effective-rank uncertainty** (arXiv 2510.08389) — covariance
  spectrum of internal states. Reported to beat established baselines for hallucination detection.
  Closest *representation-geometry* baseline; our epistemic term is arguably a **task-projected**
  refinement of these (see `02-method.md` §Why this is epistemic).
- `[SNIP]` **The Anatomy of Uncertainty in LLMs** (arXiv 2603.24967, ICBINB @ ICLR 2026) — argues the
  aleatoric/epistemic dichotomy is *insufficiently actionable* and proposes three components: input
  ambiguity, knowledge gaps, decoding randomness. **We should engage this directly** — our
  layerwise decomposition arguably operationalises their "knowledge gaps" axis mechanistically, and
  their critique is a reviewer's first objection to any 2-way decomposition paper.
- `[SNIP]` *Learning Uncertainty from Sequential Internal Dispersion* (2604.15741), *Internal
  Attention Divergence Signals* (2605.05025), *DECK taxonomy* (2606.02289), black-box UQ evaluation
  (2606.19868). All 2026, all internal-signal-based. **Verify all before submission.**
- `[SNIP]` *Efficient Epistemic Uncertainty Estimation for LLMs via Knowledge Distillation*
  (2602.01956) — distils epistemic uncertainty; check whether it pre-empts our efficiency claim.
- `[SNIP]` **LoRA ensembles / Laplace-LoRA** (arXiv 2402.12264 and successors) — posterior over
  *model* weights. This is the philosophically "correct" but expensive route: it requires fine-tuning
  and multiple model copies. Our claim is that a posterior over a *cheap read-out map* recovers much
  of the signal at ~7% inference overhead and **zero modification to the base model** — a claim we
  must test head-to-head, since a LoRA ensemble is the natural "upper bound" reference.

**Honest framing:** LLM UQ is saturated with scores. A new score that wins by 2 AUROC points is not a
contribution in 2026. **Our contribution must be structural and mechanistic, not a leaderboard
delta.** Moreover, uncertainty is not uniformly predictive of hallucination across regimes. See
`03-research-plan.md` §What makes this a paper.

---

## 5. Depth, saturation, and layer-contrastive decoding

- `[SNIP]` **DoLa** (arXiv 2309.03883) — contrasts final-layer against a dynamically chosen premature
  layer's logits to improve factuality. **This is the closest prior work to our inference-time
  intervention (H5) and must be differentiated sharply.**
  *Difference:* DoLa contrasts two **point estimates** at two depths, amplifying their difference.
  We shrink the final distribution toward a reference **in proportion to a posterior-derived
  epistemic quantity**. DoLa sharpens (and can amplify spurious shifts — a criticism already raised
  in follow-up work about JSD-based layer selection); ours *softens where evidence is weak*, which is
  the direction calibration actually requires. They are complementary, and DoLa is a baseline, not a
  competitor — but a reviewer will ask, so this must be in the paper's §2.
- `[SNIP]` **Saturation events / lock-in** — top-1 tokens lock in before the final layer; sequential
  lock-in for top-k; early-exit methods exploit this ("How Do LLMs Use Their Depth?", 2510.18871).
  Also `[SNIP]` layerwise factual recall: core facts enriched in **early/middle MLP layers**,
  propagated by attention (2502.10871, 2410.14387).
- `[ABS]` **HalluTracer** (2608.16353) — averages learned truth logits across every layer. It makes
  full-depth aggregation an explicit competitor, but uses correctness supervision and does not
  measure posterior contraction or a lock-in/collapse gap.

**Where our H1/H2 sit relative to this:** saturation work measures when a point estimate stops
changing; TriLens measures entropy along depth; HalluTracer aggregates supervised truth signals
across depth. We measure when *posterior lens spread* collapses and compare that event with point
prediction lock-in. The defensible hypothesis is specifically that **ECD and LID dissociate and their
gap carries information beyond all three alternatives**. The September search found no prior work
defining that quantity, but this absence claim remains provisional.

---

## 6. Novelty claims we can defend

Stated as falsifiable claims, weakest first:

1. **N1 (construction; provisional absence claim).** The September 9 targeted search found no
   posterior over tuned-lens translators yielding a distribution over vocabulary distributions at
   every layer. *(BLL puts a posterior on activation-to-activation maps; Liu et al. perturb model
   parameters/activations; neither is a posterior vocabulary lens.)*
2. **N2 (decomposition).** Per-layer BALD decomposition of an LLM's *internal* predictive
   distribution into epistemic (MI) and aleatoric (expected entropy) trajectories across depth is
   not present in the work found so far. *(TriLens computes total entropy; UAT-Lite attributes
   MC-dropout variance in encoder classifiers; Liu et al. combine model and token sampling at the
   output; 2602.04596 decomposes TabPFN predictions without internal layer trajectories.)*
3. **N3 (phenomenon).** The **dissociation between confidence lock-in depth and epistemic collapse
   depth** as a hallucination signature — "confident without becoming informed" — is a new, sharply
   falsifiable empirical claim. The novelty is the *ECD–LID dissociation from posterior spread*, not
   the generic use of entropy, truth signals, or full-depth trajectories.
4. **N4 (methodology).** Grounding epistemic uncertainty in **measured pretraining-corpus frequency**
   (open-data models + n-gram indexing) and in **controlled synthetic knowledge implantation**,
   rather than in correctness labels. Posterior-risk benchmarks now supply a nearby oracle-evaluation
   philosophy, so the novelty is the **LLM-specific frequency + implantation design and its use to
   validate a depth-resolved lens quantity**, not controlled uncertainty evaluation in general.
5. **N5 (mechanism).** Attributing *posterior-derived epistemic reduction* to attention vs MLP via the
   additive residual decomposition, followed by causal necessity/sufficiency tests. Module-wise
   entropy (TriLens), layerwise variance attribution (UAT-Lite), and depth aggregation (HalluTracer)
   already exist; descriptive attribution alone is not novel.
6. **N6 (application).** Epistemic-proportional shrinkage driven by the posterior lens, with a
   closed-form sampling-free estimator cheap enough to run online. Uncertainty-aware inference and
   perturbation-based Bayesian detection already exist, so the intervention must be distinguished by
   its signal, direction, calibration-at-matched-accuracy result, and measured cost.

**The claim we should lead with is N3 + N4**, because N1/N2 are constructions that a competent group
could replicate in a month, whereas a validated *phenomenon* with a *rigorous ground-truth anchor* is
durable.

---

## 7. Pre-submission verification checklist

Everything marked `[SNIP]` above is from search snippets and **has not been read**. Before any
submission or public claim:

- [x] Read TriLens (2606.01033) in full — completed 2026-09-09; no posterior/BALD decomposition.
- [ ] Read HalluTracer (2608.16353) in full — highest new contamination risk for N3/depth claims.
- [ ] Read Liu et al. noise injection (2502.03799) in full — required model-posterior comparator.
- [ ] Read posterior risk (2608.05995) in full — required to formalise oracle validation for N4.
- [ ] Read Agnimo et al. (2605.27016) in full — required to stratify H2 by hallucination regime.
- [ ] Read effective-rank UQ (2510.08389) — highest contamination risk for the geometry baseline.
- [ ] Read *Anatomy of Uncertainty* (2603.24967) — shapes our framing of the 2-way decomposition.
- [ ] Read 2604.15741, 2605.05025, 2606.02289, 2602.01956, 2606.19868.
- [ ] Read IG-Lens (2606.29693), SemRF (2606.32022).
- [x] Read *Confidence Regulation Neurons* (2406.16254) — **main text and appendices A–E read by
  2026-11-14**; appendices F–I (further figures on other models and on induction) seen by
  heading only. See §8. Nearest known work for the norm / final LayerNorm / confidence link
  behind the estimate-norm finding (sixth log entry of 2026-11-11). **Abstract to §4 checked
  2026-11-12** (HTML of v2, quoted by a sub-agent):
  - Entropy neurons "influence the final layer normalization (LayerNorm) scale to effectively
    scale down the logits" and work "by writing onto an unembedding null space, allowing them to
    impact the residual stream norm with minimal direct effect on the logits themselves".
  - `pythia-410m` is in the main text: "We explore this hypothesis using the 410M-parameter
    Pythia model" (§4); §3.4 repeats the analysis on "GPT-2 Medium, Pythia 410M and 1B".
  - In the part read it concerns the last hidden state only: no intermediate layer, no logit or
    tuned lens, and no correlation between the norm and entropy over ordinary tokens.
  - So the general link is published, on our model. A lens estimate's norm predicting that
    lens's error is not in the part read.
- [x] Three items surfaced by search on 2026-11-12, **read on 2026-11-14 to the extent given in
  §8** (the first in full, the other two in part). As first recorded, all `[SNIP]`:
  *On the Effect of Uncertainty on Layer-wise Inference Dynamics* (2507.06722; tuned-lens
  trajectories of certain against uncertain predictions); *Pretrained LLMs Learn Multiple Types
  of Uncertainty* (2505.21218; linear probes at intermediate layers); *Detecting the Semantic
  Fixed Point* (ICML 2026 oral; early exit from the normalised update norm). Three searches for
  a lens estimate's norm as a predictor of that lens's error, or for an ensemble of tuned
  lenses, returned nothing closer. That is a search result, not a novelty claim.
- [ ] Read UAT-Lite (2602.02952), TrapQA (2607.00447), SpanUQ (2607.05721), and visual logit-lens
  uncertainty (2608.07302) before making broad attribution, grounding, or efficiency claims.
- [ ] Search again ~2 weeks before submission; the 2026 lens/UQ space is moving monthly.
- [ ] Check OpenReview for in-review submissions (ICLR 2027 cycle) — arXiv alone is insufficient.
- [ ] Confirm the Laplace-bridge formula against Hobbhahn et al. rather than trusting recollection.

---

## 8. Reads of 2026-11-14, for the negative/methods note

**Why.** [`12-negative-methods-note.md`](12-negative-methods-note.md) said the nearest papers
had not been read in full. These are the reads it owed, plus three papers that three new
searches surfaced (a fourth search only located a paper by its title).

**How.** Each PDF was fetched from arXiv or the proceedings site and its text extracted with
`pdftotext`. The parts listed were read here in that text. Figures were not inspected. "Term
check" means a search of the whole extracted text for the listed words. The PDFs are not kept
in the project; the first 16 hex digits of each file's sha256 are given so that the copy can
be identified.

| Paper | Copy read | Read | Tag |
|---|---|---|---|
| Belrose et al., tuned lens (2303.08112) | v6, 25 pages, `641bbdb6e070ace8` | Appendices A–E; main-text quotes of 2026-11-12 checked against this copy; term check | `[READ]` for appendices A–E; main text by quotation only |
| Stolfo et al., *Confidence Regulation Neurons* (2406.16254) | v2, 25 pages, `7607534c416bbe3a` | §5 to the conclusion, appendices A–E; F–I by heading only; term check | `[READ]` for the main text and A–E |
| Kim, Yoo and Oh, *On the Effect of Uncertainty on Layer-wise Inference Dynamics* (2507.06722; ICML 2025, PMLR 267) | v2, 10 pages, `0329047e06af4b9d` | In full; term check | `[READ]` |
| Cohen, Fahn and de Melo, *Pretrained LLMs Learn Multiple Types of Uncertainty* (2505.21218) | v1, 22 pages, `7b4951bdf4397c95` | Abstract, introduction, method and experimental setup; term check | Read in part |
| Gu, Qiao and Luo, *Detecting the Semantic Fixed Point: A Geometric Framework for Efficient Inference* (ICML 2026, PMLR 306) | Proceedings PDF, 34 pages, `a732b794bc1e276c` | Abstract, introduction and the method sections, long lines of the extracted text only; term check | Read in part |
| Young, *Epistemic Uncertainty Is Not the Reducible Kind* (2606.12646) | v1, 13 pages, `6c9f8fe02ec1f472` | Abstract, introduction and list of contributions; term check | Read in part |
| Kang and Choi, *Impact of Co-occurrence on Factual Knowledge of Large Language Models* (2310.08256) | v1, 15 pages, `22b37defe6e9030a` | Abstract and introduction; term check | Read in part |
| Pettyjohn et al., *Interpreting Language Model Hidden States at Scale* (2608.10260) | v1, 32 pages, `dbe3217448804136` | Abstract and introduction; every passage with "ensemble", "bootstrap", "uncertain" or "per-token" | Read in part |

### What each says, for the note

- **Kim, Yoo and Oh (2507.06722) is the nearest published result, and it is a negative one of
  the same kind.** One tuned lens per model, five models, eleven multiple-choice datasets.
  "Using incorrect predictions as those with higher epistemic uncertainty, our results show
  aligned trajectories for certain and uncertain predictions that both observe abrupt increases
  in confidence at similar layers." The layer at which the top prediction settles correlates
  with incorrectness only weakly ("80% below 0.300", "97% positive"). It has no ensemble of
  translators, no posterior, and no measure of the lens's own error (term check: "ensemble",
  "bootstrap", "posterior", "Bayesian", "disagree" and "variance" do not occur). Its proxy for
  epistemic uncertainty is answer correctness, the proxy this programme set out to avoid.
- **Stolfo et al. (2406.16254) stays confined to the final layer.** "Our study focuses
  exclusively on two particular types of final-layer components". One detail matters for our
  model: "in Pythia and Gemma, this fraction is around 40%, which is significantly less than
  the 80% observed in GPT-2, LLaMA2 7B, and Phi-2", the fraction being the share of an entropy
  neuron's effect that goes through the LayerNorm scale. So on `pythia-410m` the channel from
  norm to confidence is the weaker of the two reported. No lens of any kind is used ("logit
  lens" occurs only in the reference list).
- **The tuned-lens paper has nothing on our question in its appendices either.** See §2.
- **Cohen, Fahn and de Melo (2505.21218) is a supervised probe.** "we fit a logistic-regression
  probe on the hidden states", one direction per layer and dataset, to predict whether the
  model's answer is correct; "intermediate transformer layers are typically the most
  informative". No lens ("tuned lens" and "logit lens" do not occur), no ensemble.
- **Gu, Qiao and Luo (ICML 2026) use a norm as a denominator for a different purpose.** Early
  exit when the hidden state stops changing: "the normalized step size s̃(l) = ∥u(l)∥/∥h(l)∥
  and the directional stability c(l) = cos(u(l), u(l−1))", "with no learned components". No
  lens, no ensemble. It is a neighbour of method note 4.2 (a normalised quantity) and not of
  the estimate-norm finding.
- **Young (2606.12646) argues that ensemble disagreement is not the epistemic term.** Listed
  contribution: "Ensemble disagreement tracks optimization, not the epistemic term (Section
  6)". It is a theory paper about independently trained networks; it has no lens and no
  language model. It is background for the limit "a bootstrap is not a posterior", and its
  theorems were not read.
- **Kang and Choi (2310.08256) already show that co-occurrence predicts recall.** "LLMs
  struggle to recall facts whose subject and object rarely co-occur in the pre-training
  dataset", with counts from the Pile. The note's remark that co-occurrence was a better proxy
  for knowledge than subject frequency is therefore a known result. It filters out entities of more
  than three tokens (counting method, flow.txt 331–339), but reports no control of the
  frequency association for subject length. (Corrected 2026-11-15 after Codex's review; the
  term check of 2026-11-14 had missed the filter.)
- **Pettyjohn et al. (2608.10260) use "ensemble of lenses" in another sense.** "a dense
  ensemble of 482 lenses for LLaMA-3.3-70B" means one lens per hookpoint across the model, not
  several translators at one hookpoint. "bootstrap" there is for confidence intervals.

### What this changes

- **Nothing found pre-empts the note's four method notes or the estimate-norm finding,** in
  the parts read and in the term checks. That is still a statement about eight papers and
  six searches (three on 2026-11-12, three on 2026-11-14), not a claim of novelty.
- **Two things the note treated as its own are known:** that co-occurrence tracks recall (Kang
  and Choi), and that a single tuned lens does not separate certain from uncertain predictions
  by its trajectories (Kim, Yoo and Oh). Both are now cited there.
- **Left at snippet level, from the searches of 2026-11-14:** a token-length bias in fact
  probing (a probe that scores candidates by joint probability favours shorter names), which
  is near method note 4.1; and He et al., *Supposedly Equivalent Facts That Aren't?* (2503.22362),
  on entity frequency and subject position. Neither was read.
- **Still owed before a submission:** the results sections of the three partly read papers
  that bear on uncertainty (2505.21218, Gu et al., Young), a read of the two snippet-level
  items above, and a fresh search.

## 9. Reads of 2026-11-15: the rest of the owed reads, and a fresh search

**How.** As §8. The three partly read papers were finished from the same extracted text; four
new PDFs were fetched (arXiv, ACL Anthology). Every quotation below was checked in the main
session against the extracted text, with whitespace normalised.

| Paper | Copy read | Read | Tag |
|---|---|---|---|
| Cohen, Fahn and de Melo (2505.21218) | as §8 | Now also §4–§7 and appendix A (limitations); not the checklist | `[READ]` for the main text |
| Gu, Qiao and Luo (ICML 2026) | as §8 | Now also §4.2–§5, appendix D.5, start of E.1; tables garbled | Read in part |
| Young (2606.12646) | as §8 | Now also §6–§7, experiments, discussion, appendix C | `[READ]` for the main text |
| He et al., *Supposedly Equivalent Facts That Aren't?* (2503.22362; COLM 2025) | v2, 19 pages, `5775b0376e947d24` | Abstract to conclusion; appendices by word search | `[READ]` for the main text |
| Jinno, Hayashi, Sakai, Kamigaito and Watanabe, *Cosine Similarity as Logits?* (EACL 2026, pp. 8188–8200; ACL Anthology 2026.eacl-long.382) | 13 pages, `18b4a46071b2b45f` | Abstract, introduction, §5.3 | Read in part |
| Brzezinka, *Graded Entity-Familiarity Readouts* (2607.13568) | v1, 16 pages, `f150e3ae5a319c42` | Abstract; word search for length | `[ABS]` |
| Li, *The Geometry of Uncertainty in Language Model Representations* (AACL 2026, 2026.aacl-long.122) | 20 pages, `935c43835ca37f54` | Abstract; word search | `[ABS]` |

**What each adds.**
- Cohen et al.: "correctness is treated as a proxy for uncertainty" (limitations); directions
  for different datasets "frequently near-zero" in cosine similarity. No frequency or length
  control, no lens, no ensemble.
- Gu et al.: "Removing normalization degrades retention to 80.8%, confirming that
  scale-invariance is essential". Removing the normalisation tests the raw numerator; the norm of the state alone is not
  tested; neighbour of method note 4.2 only.
- Young: "the dispersion is controlled by the training procedure rather than by EU"; the
  ensemble "misestimates the epistemic term by the factor (α/τ)², unbounded in both directions
  and controlled by an optimization hyperparameter". Seed and initialisation ensembles; no
  bootstrap, no ridge.
- He et al.: "facts with a high-frequency subject and a low frequency object are better
  recognised than their inverse … The pattern reverses in low-to-high frequency settings". No
  control or mention of subject length in tokens.
- Jinno et al. (the "token-length bias" item of §8): "The reliance on joint probability may
  introduce a token length bias, favoring candidates with shorter names" (BEAR, object names).
  The intro and §5.3 give different p-values for the same correlation (10^-51 vs 10^-5).
- Brzezinka; Li: abstracts only; length matched for fabricated names (Brzezinka), surface
  features balanced (Li). No lens, ensemble or norm predictor.

**Searches.** Four, generic terms only: ensembles or bootstraps of tuned lenses; epistemic
uncertainty from intermediate layers and entity frequency; norm of hidden state predicting lens
error; length confounds in fact probing. Seen only in snippets, not read: arXiv 2510.04013 (lens
features for correctness prediction), an ESANN 2026 lens paper (ES2026-221).

**What this changes.** Nothing read anticipates the estimate-norm finding, and no paper states
method notes 4.1–4.4 in the note's form, though each has neighbours (Li's surface baseline
includes next-token entropy, near 4.3; Gu's exit decoder is a logit-lens readout of the final
norm and head): thirteen papers and ten searches in all, not a claim of novelty. After Codex's
review (message 11, `results/phaseA/review_codex_2026-11-15.txt`) the note's wording was
narrowed accordingly. Method note 4.1 now
has a published neighbour (Jinno et al., object-name length under candidate scoring), which
the note cites; none of the papers ties subject frequency to subject length.

## 10. The last four sources (2026-11-16)

Read by a sub-agent on 2026-11-16. Every quotation below was checked in this session against
the saved extracted text with whitespace normalised. Four quotations differed only by layout:
curly apostrophes, a subscript line break, and OCR errors in Pearson. Pearson's wording and his
formulas (iv)–(vi) were checked against the page images of pp. 490 and 493. The searches used
generic terms and the paper identifiers only.

| Source | Copy read | Read | Tag |
|---|---|---|---|
| Liu, Jain, Diab and Subramani, *LLM Microscope: What Model Internals Reveal About Answer Correctness and Context Utilization* (arXiv 2510.04013) | v1, 36 pages, `884af711afd6d6bc` | Abstract to conclusion; appendices B.2, B.3, D.1 and E; word search | `[READ]` for the main text |
| Trimigno, Lombardo and Cagnoni, *Low-Rank Lens for Scalable LLMs Interpretability* (ESANN 2026, ES2026-221, pp. 35–40, doi 10.14428/esann/2026.ES2026-221) | 6 pages, `f424d556d4e59d90` | In full | `[READ]` |
| Pearson, *On a form of spurious correlation which may arise when indices are used in the measurement of organs* (Proc. R. Soc. Lond. 60: 489–498, 1897) | archive.org scan of the JSTOR copy, 10 pages, `9aba3836e2b612df`; archive.org OCR | In full; formulas from the page images | `[READ]` |
| Geifman and El-Yaniv, *Selective Classification for Deep Neural Networks* (arXiv 1705.08500, v2; NeurIPS 2017) | 12 pages, `91899dfcbc41553f`; the arXiv text, not the camera-ready | In full to the acknowledgments | `[READ]` |

**What each adds.**
- **LLM Microscope:** the nearest neighbour of note §6 item 2 (the model's own error).
  - It predicts the model's answer correctness from first-output-token internals: "a simple
    classifier trained on intermediate layer activations of the first output token can predict
    output correctness with about 75% accuracy".
  - Its features include logit-lens and tuned-lens features. It uses the released tuned lenses
    and trains no translators. It finds that "Tuned Lens performs comparably to Logit Lens" and
    that "Entropy and cross-entropy from the final layer emerge as the most important
    features".
  - It has no ensemble, no bootstrap, and no prediction of the lens's own error. Hidden states
    are z-scored, and it reports that the classifier "is robust to the absolute magnitude of
    hidden state feature values", so no norm is used as a feature.
  - A row of its Figure 8 is labelled "forward kl" for logit-lens features. The text never
    defines it. It may be the lens's KL to the output, used as an input; the released code was
    not checked.
  - It is the kind of trained error predictor that note §6 item 2 says was not compared.
- **LoRA-Lens (ESANN):** low-rank residual translators trained on the tuned-lens KL objective,
  with more than 95% fewer parameters. KL appears only as the loss and as an aggregate fidelity
  metric (RAF). It has no ensemble, no norm ("norm": 0 hits), no per-example error prediction
  and no correctness target.
- **Pearson (1897):** the classical source for method note 4.2.
  - "If u = f1(x, y) and v = f2(z, y) be two functions of the three variables x, y, z, and these
    variables be selected at random so that there exists no correlation between x, y, y, z, or
    z, x, there will still be found to exist correlation between u and v." (p. 489–490)
  - "The particular case that is likely to occur is when u and v are indices with the same
    denominator" (p. 490).
  - Formula (vi), p. 493, gives the spurious value for uncorrelated parts:
    ρ0 = v3²/(√(v1²+v3²)·√(v2²+v3²)), which is 0.5 when the coefficients of variation are equal.
  - His case is two ratios that share a denominator. Note 4.2 is a neighbouring one: a single
    ratio, `D_h`, against an outcome its denominator itself predicts. Pearson supports the
    general caution, not the exact form.
- **Geifman and El-Yaniv (2017):** the classical source for the selective-risk framing of §3.6
  and method note 4.4.
  - Coverage φ(f, g) = E_P[g(x)]. Selective risk R(f, g) = E_P[ℓ(f(x), y) g(x)]/φ(f, g).
    "The entire performance profile of such a classifier can be specified by its risk-coverage
    curve".
  - They fix a target risk and maximise coverage: "Among all classifiers satisfying (2), the
    best ones are those that maximize the coverage". The note fixes the coverage (20%
    rejection) instead.
  - Its comparison of softmax response with MC-dropout variance ("risk-coverage profile for SR
    and MC-dropout is nearly identical" on CIFAR, SR "significantly better" on ImageNet) is a
    loose precedent for the note's finding that a sampled-model spread adds little over a
    single model's confidence. That precedent is for a classifier's own error, not a lens's.

**What this changes.**
- Neither lens paper anticipates the estimate-norm finding. Neither has a translator ensemble,
  and neither predicts the lens's own error.
- LLM Microscope becomes the published comparator that note §6 item 2 lacks: a supervised
  correctness predictor on lens features and hidden states.
- Pearson and Geifman and El-Yaniv give the general checks of notes 4.2 and 4.4 their classical
  references.
- Totals: the thirteen papers and ten searches of §9, plus these four sources. Nothing named as
  unread in §9 remains unread, apart from the parts listed there (He et al.'s appendices, most
  of Jinno et al., Gu et al.'s appendix E.2).
