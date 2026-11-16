# Method: The Bayesian Lens

## 1. Setup and notation

A frozen decoder-only LM with `L` blocks. At token position `t`, the residual stream after block `l`
is `h_l ∈ R^d`. The model's output distribution is

```
p_L(y | h_L) = softmax( W_U · LN(h_L) ),    W_U ∈ R^{|V|×d}
```

**Tuned lens** (Belrose et al. 2023): an affine *translator* `T_l(h) = A_l h + b_l` trained on plain
text to make the intermediate state decode like the final one:

```
p_l(y | h_l) = softmax( W_U · LN(A_l h_l + b_l) )
θ_l = (A_l, b_l) = argmin  E_h [ KL( p_L(·|h_L) ‖ p_l(·|h_l) ) ]
```

`θ_l` is a **point estimate**. Everything below follows from refusing to accept that.

---

## 2. The core construction

Place a posterior over the translator:

```
q_l(θ_l)  ≈  p(θ_l | D)          D = lens-training corpus
```

This yields, at every layer and every token position, a **distribution over next-token
distributions** — a random measure on the vocabulary simplex. The posterior predictive is

```
p̄_l(y | h) = E_{θ ~ q_l} [ p_l^θ(y | h) ]
```

### The decomposition

The standard BALD / Depeweg identity applies exactly, now *at each depth*:

```
   H[ p̄_l(·|h) ]      =     I[ y ; θ_l | h ]     +     E_{θ~q_l}[ H( p_l^θ(·|h) ) ]
   ─────────────            ──────────────────          ──────────────────────────
   U_tot(l)                 U_epi(l)                     U_ale(l)
   total uncertainty        EPISTEMIC (disagreement)     ALEATORIC (expected sharpness)
```

`U_epi(l)` is the Jensen gap: it is large exactly when posterior samples of the lens **disagree about
which token comes next**, and zero when they agree (even if they all agree on a flat distribution).

This gives three **trajectories over depth**: `U_tot(l), U_epi(l), U_ale(l)`, for every token. These
trajectories, not any single scalar, are the object of study.

---

## 3. Why this measures something epistemic (and the honest caveat)

**State the caveat first, because reviewers will:** `q_l` is a posterior over the *lens*, given the
lens-training corpus `D`. So `U_epi(l)` is, literally, *the lens's uncertainty about how to read the
model* — not the model's uncertainty about the world. Calling it "the model's epistemic uncertainty"
is an inferential leap that must be **earned empirically, not assumed**. Earning it is the entire
point of Phase 2 (§`04-experiments.md` S1–S3).

**Why the leap is nonetheless plausible.** For a Gaussian posterior over a linear read-out, the
predictive variance at input `h` is `h^T Σ_n h` — a **Mahalanobis distance in the metric induced by
the lens's data covariance**. So `U_epi` is high when `h_l` sits in a region of residual-stream space
that the reference corpus poorly constrained. Two consequences:

1. It is a **density estimate in activation space**, expressed in units of next-token disagreement.
2. It is **task-projected**: directions along which `h` varies but which do not change the vocabulary
   projection contribute *nothing*. This is the precise sense in which it should improve on raw
   Mahalanobis distance, effective rank, and EigenScore — those measure geometric atypicality
   indiscriminately; ours measures only atypicality *that changes what the model would say*.

That is a testable prediction, not a rhetorical flourish: **on inputs constructed to be geometrically
atypical but semantically routine, ours should stay low while effective-rank baselines spike.**
(Experiment S4.)

---

## 4. Posterior constructions, in increasing order of principle

`A_l` is `d×d` — for `d=4096` that is 16.8M parameters per layer. Full-covariance Bayes is hopeless;
these are the tractable routes.

### (P1) Bootstrap ensemble of lenses — *the baseline, start here*
Train `K = 8–16` lenses with different seeds and bootstrap resamples of `D`. Empirical `q_l`.
Trivially parallel, no approximation to defend, gives an honest reference for what the fancier
posteriors should reproduce. **Phase 0 uses this exclusively.**

### (P2) Low-rank variational lens ("LoRA-lens") — *the workhorse*
The tuned lens learns a small correction to identity, so parameterise it that way:

```
A_l = I + U_l V_l^T,     U_l, V_l ∈ R^{d×r},    r ∈ {16, 32, 64}
```

Mean-field Gaussian posterior over `(U_l, V_l)` only: `2·d·r ≈ 0.5M` params at `r=64`. Train by
ELBO with the KL-to-final-layer objective as the likelihood term. Cheap, and the
identity-initialisation matches tuned-lens practice.

### (P3) Bayesian last layer — *closed form*
Keep `A_l` deterministic (a trained tuned lens); put a conjugate Gaussian posterior on a final linear
map into logit space. Posterior predictive is analytic. Fastest; mathematically clean; directly
comparable to BLL's machinery but decoding **to the vocabulary**, which BLL never does.

### (P4) SWAG over the lens training trajectory
Free — collect first and second moments of `θ_l` along SGD. One training run, no extra cost. Good
sanity check on whether posterior *shape* matters.

### (P5) K-FAC Laplace on the translator
Kronecker-factored covariance makes `d×d` tractable. Most principled; use for the final headline
numbers if P2 results warrant the effort.

**Plan:** P1 for Phase 0/1 (defensible, no approximation risk), P2 as the main method, P3 for the
efficiency story, P5 if time permits. Report agreement between them — if P1 and P2 disagree
materially, the variational approximation is failing and that must be reported, not hidden.

---

## 5. Sampling-free estimation (the efficiency contribution)

Naive sampling costs `S × (d² + d|V|)` per layer per token — the unembedding dominates and is fatal
(`4096 × 150k`). Two fixes, composable:

**(a) Top-k restriction.** Evaluate only on the top-`k` candidate tokens from the final layer
(`k = 64–256`). Since both `U_epi` and `U_ale` are dominated by the head of the distribution, this is
accurate and ~1000× cheaper. Report sensitivity to `k`.

**(b) Laplace bridge — zero sampling.** Under a Gaussian posterior and local linearisation, the
top-k logit vector is approximately Gaussian, `z ~ N(μ_z, Σ_z)`, with

```
μ_z = W_U^{(k)} LN(Ā h + b̄),      Σ_z = J Σ_θ J^T,    J = ∂z/∂θ
```

`Σ_z` is `k×k`, and with a low-rank posterior `J Σ_θ J^T` is formed in `O(k·d·r)`.

The **Laplace bridge** (Hobbhahn et al.) maps a Gaussian on logits to a **Dirichlet** on the simplex,
`N(μ_z, Σ_z) → Dir(α)`. Under a Dirichlet both terms are closed-form:

```
U_ale = ψ(α_0 + 1) − Σ_i (α_i/α_0) ψ(α_i + 1)
U_tot = H[ Dirichlet mean ]
U_epi = U_tot − U_ale
```

No sampling, no Monte Carlo noise, differentiable. **⚠ Verify the exact bridge formula against the
source before implementing — do not trust recalled algebra** (`01-related-work` §7).

**Cost estimate (d=4096, L=32, k=128, r=64, 8B model):** translator `A h` ≈ 1.07 GFLOP/token summed
over layers; top-k projection and low-rank covariance add ~0.5 GFLOP. Base model is ~16 GFLOP/token.
**→ ~7–10% inference overhead, single forward pass, no model modification.** This is what makes the
inference-time application (§7) deployable rather than a thought experiment.

---

## 6. Derived statistics — the actual objects of study

From the trajectories, per token:

- **Epistemic collapse depth**
  `ECD_γ = min{ l : U_epi(l) ≤ γ · U_epi(0) }`, γ ≈ 0.5. Undefined (= L) if it never collapses.
- **Confidence lock-in depth**
  `LID = min{ l : argmax p_{l'} = argmax p_L  ∀ l' ≥ l }` — the saturation event of the existing
  depth literature.
- **Confidence-without-evidence gap**  `Δ = ECD − LID`.
  **Hypothesis H2: `Δ ≫ 0` (or ECD undefined) indicates hallucination** — the model committed to an
  answer before, or without ever, resolving its ignorance.
- **Per-layer epistemic reduction**  `ΔU_epi(l) = U_epi(l−1) − U_epi(l)`.

**Sublayer attribution (H3).** The residual stream is additive:
`h_l = h_{l−1} + attn_l(·) + mlp_l(·)`. Apply the lens to the partial sums
`h_{l−1} + attn_l` and `h_{l−1} + attn_l + mlp_l` to split `ΔU_epi(l)` into an attention share and an
MLP share. **Prediction:** mid-network MLPs dominate epistemic reduction (knowledge injection),
attention dominates aleatoric shaping (context integration), late layers do neither.

This is a clean, cheap, mechanistic readout that falls straight out of the construction — and it is
what converts a UQ score into an interpretability result.

---

## 7. Inference-time use: Epistemic Shrinkage Decoding (ESD)

**Not contrastive.** DoLa contrasts two point estimates and *sharpens*. Bayesian model averaging
*softens where evidence is weak* — which is what calibration requires.

```
p_out(y) ∝ p_L(y)^{1/τ(u)},        τ(u) = τ_0 · (1 + α · u_epi)
```
or equivalently, shrinkage toward a reference (unigram or early-layer prior):
```
p_out = (1 − λ(u_epi)) · p_L  +  λ(u_epi) · p_ref
```

`u_epi` is the per-token epistemic score, taken at the depth chosen on validation data (candidate:
the layer of maximal `ΔU_epi`, i.e. the retrieval band). `α, λ` fit on held-out data by NLL.

Key property: unlike global temperature scaling, this is **input-adaptive and derived**, not tuned
per-dataset — the modulation comes from a posterior quantity rather than a free knob.

**Evaluation:** ECE / adaptive ECE, NLL, Brier, selective risk (AUARC), risk at fixed coverage, and
— non-negotiable — **task accuracy must not degrade**. Calibration bought with accuracy is not a
result.

**Conformal variant.** Use `u_epi` as a nonconformity score for split-conformal selective generation,
giving distribution-free coverage guarantees. Novel in that the score is internal, per-token, and
single-pass — no sampling, unlike semantic-entropy-based conformal methods.

---

## 8. What the lens is trained on (a design decision that matters)

The choice of `D` **defines** what "epistemic" means here — the posterior is only ever uncertain
relative to a reference corpus. Three options, to be treated as an ablation, not a detail:

1. **Generic web text** (Pile/Dolma slice) — `U_epi` reads as "atypical relative to pretraining-like
   text."
2. **Task-domain text** — sharper, but risks the lens absorbing task knowledge and masking the
   model's own gaps.
3. **Matched to the model's actual pretraining corpus** (possible for Pythia/OLMo/Apertus) — the
   cleanest interpretation, and the one that makes the frequency-grounding experiment (S1) coherent.

**Default: (3) where available, (1) otherwise.** Report sensitivity — if `U_epi` is highly sensitive
to `D`, that is a genuine limitation and must be stated plainly.

---

## 9. Minimal falsifiable core

If only one experiment could be run, it is this: **fit P1 on Pythia-1.4B, compute
`U_epi(l), U_ale(l)` on factual-recall prompts stratified by pretraining-corpus frequency, and check
whether `U_epi` decreases with frequency while `U_ale` does not.**

If both move together, the decomposition is measuring one thing wearing two hats, and the programme's
central premise is wrong. That is the kill criterion, and it is cheap to reach — see
`07-risks.md`.
