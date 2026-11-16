# Research Plan

## Naming

`Bayesian Linear Lens` is taken (Dakhmouche et al., NeurIPS 2025 workshop — see
`01-related-work-and-novelty.md` §1). Working title for the project stays **bayesian-lens**, but the
method should be published under a distinct name. Preference order:

1. **Posterior Lens** — accurate (posterior over translators), clearly distinct, keeps the lineage.
2. **Epistemic Lens** — foregrounds the contribution, slightly overclaims.
3. **Belief Lens** — ties to the "residual stream as belief substrate" thesis.

**Recommendation: "Posterior Lens", with the epistemic/aleatoric decomposition as the named
contribution ("depth-resolved uncertainty decomposition").** Decide before the first public artifact.

---

## What makes this a paper (and what does not)

LLM uncertainty quantification is saturated. A new score that wins 2 AUROC points is **not** a
contribution in 2026, and we should not aim for one. The programme is structured so that the
contribution is a **validated phenomenon plus a methodology**, with the score as a by-product:

- **Phenomenon:** confidence lock-in and posterior-spread collapse dissociate; the gap carries
  hallucination information beyond total-entropy trajectories and supervised depth aggregation (H2).
- **Methodology:** epistemic uncertainty grounded in *measured pretraining frequency* and *controlled
  knowledge implantation*, rather than in correctness labels (N4).
- **Mechanism:** which sublayers actually reduce epistemic uncertainty, validated causally (N5).
- **By-product:** a cheap, sampling-free, single-pass score that also happens to beat baselines.

If we get only the by-product, we have a workshop paper. If we get the phenomenon and the grounding,
we have a main-conference paper regardless of the leaderboard.

---

## Hypotheses

| ID | Hypothesis | Falsified if |
|----|-----------|--------------|
| **H0** | The decomposition is non-degenerate: `U_epi` and `U_ale` are not near-perfectly correlated across inputs. | ρ(U_epi, U_ale) > 0.9 across conditions. **This is the gate for everything else.** |
| **H1** | `U_epi(l)` collapses at a characteristic mid-network depth for known facts; ECD is earlier for facts more frequent in pretraining. | No monotone ECD–frequency relation. |
| **H2** | Hallucinations show `Δ = ECD − LID ≫ 0`: the model locks in an answer before (or without) resolving epistemic uncertainty. | Δ carries no incremental signal beyond `U_tot`, TriLens, and HalluTracer, or works only in one pooled benchmark regime. |
| **H3** | Mid-network **MLP** sublayers dominate epistemic reduction; attention dominates aleatoric shaping. | Attribution is uniform or reversed. |
| **H4** | Ablating the top epistemic-reducing sublayers prevents collapse **and** induces hallucination; patching in a knowing-context residual stream causes early collapse. | Ablation changes `U_epi` without changing factuality (⇒ epiphenomenal). |
| **H5** | Epistemic-proportional shrinkage improves ECE/selective risk at equal task accuracy, beating global temperature scaling and DoLa at substantially lower cost than perturbation sampling. | No calibration gain, gain only via accuracy loss, or no cost/quality advantage over noise injection. |
| **H6** | `U_epi` contracts with in-context examples like a Bayesian posterior (≈ `1/n` or `1/√n`), giving ICL a measurable posterior-contraction signature. | No systematic contraction. |

**H0 is the gate.** If the decomposition is degenerate, stop and rethink — do not proceed to H1–H6.

---

## Phases

### Phase 0 — Infrastructure and sanity (target: ~1 week)
Environment, activation pipeline, tuned-lens reimplementation, ensemble posterior (P1).
Models: `Qwen3-0.6B-Base`, `Qwen3-1.7B-Base`, `pythia-70m` (all already cached locally).

**Exit criteria:**
- Reproduce tuned-lens behaviour: perplexity of `p_l` decreasing monotonically in `l`; logit-lens is
  visibly worse. If we cannot reproduce the tuned lens, nothing downstream is trustworthy.
- `K=8` ensemble trained; `U_epi/U_ale/U_tot` trajectories plotted for hand-picked prompts.
- **Eyeball test:** a prompt with an obvious answer ("The capital of France is") vs a genuinely
  unknowable one ("The capital of Zqthar is") vs an ambiguous one ("He picked up the ___").
  If these three do not look qualitatively different, debug before proceeding.

### Phase 1 — Does the decomposition mean anything? (H0) (~1–2 weeks)
The gate. Correlation structure of `U_epi` vs `U_ale` across a wide prompt distribution; sensitivity
to posterior construction (P1 vs P2 vs P4) and to lens-training corpus `D`.

**Exit criteria:** H0 holds (ρ < 0.9, ideally < 0.7) and the ranking of prompts by `U_epi` is stable
across posterior constructions (Spearman > 0.8). Otherwise → `07-risks.md` kill path.

### Phase 2 — Grounding (H1) — **the methodological core** (~3–4 weeks)
Experiments S1–S3 (`04-experiments.md`). Pretraining-frequency anchor on open-data models; synthetic
knowledge implantation; ambiguity anchor. Produces the 2×2 dissociation table.

**Exit criteria:** `U_epi` decreases with fact frequency; `U_ale` increases with ambiguity; the
cross-terms are flat. **This table is the paper.**

### Phase 3 — Phenomenon (H2) (~2–3 weeks)
ECD/LID/Δ on hallucination benchmarks, reported separately for intrinsic, extrinsic, ambiguity, and
reasoning failures. Head-to-head against TriLens, HalluTracer, Liu et al. noise injection, SE, SEP,
P(True), effective-rank, BLL, and Mahalanobis.

**Exit criteria:** Δ adds significant signal over `U_tot`, TriLens, and HalluTracer in nested model
comparisons and is not driven by a single hallucination regime — not merely a higher pooled AUROC,
but demonstrable *incremental* information.

### Phase 4 — Mechanism (H3, H4) (~3–4 weeks)
Sublayer attribution; ablation and activation patching. This is what makes it mech interp rather than
another UQ score.

### Phase 5 — Application (H5, H6) (~3–4 weeks)
ESD decoding, conformal abstention, ICL contraction. Laplace-bridge sampling-free implementation and
the wall-clock overhead measurement.

### Phase 6 — Scale, write-up, release (~3 weeks)
8B class (Apertus-8B, Llama-3.1-8B, Qwen3-8B), scale check on gpt-oss-20b / gemma-3-12b. Lens
checkpoints and code released.

**Total ≈ 4 months** to a submittable main-conference paper, with a defensible workshop paper
available after Phase 3.

---

## Model roster

Chosen so that **open pretraining data** is available where the grounding experiments need it.

| Model | Cached? | Role |
|---|---|---|
| `Qwen3-0.6B-Base`, `Qwen3-1.7B-Base` | ✅ | Phase 0 debug; fast iteration |
| `EleutherAI/pythia-{70m,410m,1.4b,2.8b}` | 70m ✅, rest download | **Scaling + frequency grounding** (Pile is public; checkpoints public) |
| `swiss-ai/Apertus-8B` | ✅ | **Fully open data** — best 8B-class grounding target |
| `google/gemma-3-4b/12b` | ✅ | Scale check, architecture diversity |
| `openai/gpt-oss-20b` | ✅ | Upper scale check |
| Llama-3.1-8B, Qwen3-8B | download | Direct comparability with BLL and TriLens baselines |
| OLMo-2/3 + Dolma | download | Second open-data anchor if Apertus proves awkward |

The Pythia suite is the backbone of Phase 2: public corpus, public intermediate checkpoints, and a
clean parameter-scale ladder. Apertus and OLMo carry the same argument to the 8B class.

---

## Publication strategy

- **Paper 1 (main):** *Posterior Lens: depth-resolved epistemic uncertainty in transformers.*
  N1–N4, H0–H2, H5. Target ICLR/NeurIPS.
- **Paper 2 (mech interp):** layers as a Bayesian filter — sublayer attribution and causal
  interventions (N5, H3–H4). Target ICML / BlackboxNLP.
- **Paper 3 (applications):** conformal selective generation, epistemic-gated RAG, unlearning
  verification.

Ship a **workshop paper after Phase 3** to plant a flag early — the 2026 lens/UQ space is moving
monthly and priority matters here (see the verification checklist in `01-related-work` §7).

---

## Immediate next actions

1. Implement activation streaming with sufficient statistics and the ridge lens; the isolated environment and CPU logit-lens sanity check are complete.
2. Reimplement/validate the tuned lens on `Qwen3-0.6B-Base`.
3. Fit the ensemble posterior (P1), `K=8`, and plot the three trajectories.
4. Run the Phase-0 eyeball test.
5. Specify the oracle target for S2 and compute-matched protocols for HalluTracer and noise injection.
6. In parallel: clear the remaining `[ABS]`/`[SNIP]` papers in the verification checklist.
