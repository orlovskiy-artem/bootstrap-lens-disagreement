# Proposal: Steering Epistemic and Aleatoric Uncertainty Separately (S11)

**Status:** proposed 2026-11-10. Selected as the current focus (decision D-14 in
[`00-research-log.md`](00-research-log.md)). **Phases A and A′ are done** (same day; second and
third entries in the log). The sensor passes G0 and G1. **Phase B is on hold**: what the sensor
measures has the opposite relation to the model's confidence from the one this proposal assumed.
**Gate G2 has since failed on `pythia-410m`** (fourth entry): with subject length held fixed,
disagreement rises with a subject's pretraining frequency instead of falling. The model knows only
7% of the facts used, so this is a lack of support rather than a clean refutation.

> **Read before Phase B.** S0 on 49,152 held-out positions (Phase A′) found that lens disagreement
> is real, stable and not a function of entropy (G1 passes), but that it is **highest where the
> model ends up confident**: correlation with the model's output entropy is −0.3 to −0.6 for the
> entropy-free measures at layers 8–20. What it does predict is where the lens misreads the model
> (+0.2 to +0.3 with entropy held fixed). The 36-prompt panel in Phase A had the same sign.
> **The predictions in §3.6 assumed the opposite and should be treated as withdrawn.** If the
> experiment is run at all, build the handles from `D_h` or `D_z`, not from `U_epi` in nats, and
> write new predictions first.
>
> S1 on 1,525 PopQA facts (same day) agrees: at the position where the object is predicted,
> disagreement is higher for frequent subjects (+0.08 to +0.19, subject length held fixed) and
> higher on the facts the model gets right (+0.10 to +0.14). The uncontrolled comparison shows the
> opposite, because rare subjects have more tokens. The supervised known/unknown direction (control
> C3) and any known-against-unknown prompt set must therefore match on subject length in tokens.

**One-line version.** The posterior lens makes `U_epi` and `U_ale` differentiable functions of the
residual stream. Use them to *move* the residual stream, and test whether the model's behaviour
changes in two different, predicted ways.

---

## 1. Why this, and why now

The programme so far only **reads** uncertainty. Reading leaves the central liability open (R2): the
posterior is over the lens, so `U_epi` might be "how hard this state is to read", not "what the model
does not know".

A **write** experiment attacks R2 directly and early. If pushing the residual stream along a
lens-derived epistemic direction changes knowledge-related behaviour specifically, the model is
causally reading what the lens is uncertain about. If it changes nothing, that is a clean negative
for R2, learned before the 4-month plan is spent.

It complements S8 rather than replacing it. S8 intervenes on sublayers and checks `U_epi`. S11
intervenes on `U_epi` and checks behaviour.

It does **not** replace gates G1/G2. Those still decide whether the decomposition means anything.

---

## 2. Claim and hypotheses

**Claim.** Epistemic and aleatoric uncertainty, as defined by a posterior over lens translators, are
separate causal handles on a language model: moving one changes whether the model treats something
as known; moving the other changes how it spreads probability over valid answers.

| ID | Hypothesis | Falsified if |
|----|-----------|--------------|
| **H7** | *Causal reading.* Lens-derived directions are read by the model: steering along them shifts knowledge-related outcomes beyond what norm- and effect-matched random directions do. | No outcome leaves the random-direction band at any layer, for either direction construction. |
| **H8** | *Dissociation.* At matched effect on the output distribution, the epistemic direction moves abstention and responsiveness to in-context evidence; the aleatoric direction moves the spread over valid answers and leaves the other two unchanged. | The two directions produce the same outcome profile. |
| **H9** | *Induced fabrication.* Lowering epistemic uncertainty on fictitious entities reduces abstention and concentrates probability on one specific answer. | No change, or change only in total entropy. |
| **H10** | *The posterior is needed.* A direction from total entropy of a single lens moves both outcome families together and cannot reproduce the dissociation. | The total-entropy direction reproduces it. |

**What is explicitly not claimed as new:** that steering an internal direction can flip a model
between abstaining and hallucinating. That is published (§8).

---

## 3. Method

### 3.1 Sensor (already specified elsewhere)

Bootstrap ridge-lens ensemble, P1 in [`02-method.md`](02-method.md) §4. **As built in Phase A:**
full-rank affine map with a residual target, 32 sufficient-statistic chunks, `K = 16` resampled
ridge solves, decomposition in float64 from the KL form.

Per layer `l` and at the prediction position:

```
ĥ_k    = h_l + [h_l, 1] · W_k                 k = 1..K, full rank
p_k    = softmax( W_U · LN( ĥ_k ) )
U_tot  = H[ mean_k p_k ]
U_ale  = mean_k H[ p_k ]
U_epi  = mean_k KL( p_k ‖ mean_k p_k )  =  U_tot − U_ale
```

The original plan was a PCA-reduced input (`p = 256`). That lens fails G0 — it is worse than the
logit lens in late layers, because the discarded low-variance directions carry real predictive
information. So the lens now reads every direction, and there is no built-in subspace restriction:
"stay on the manifold" has to come from construction (S) or from an explicit projection, and the
assumption that low-variance directions are ones the model ignores is **false** for this model.

### 3.2 Direction constructions

Two constructions, both label-free. Report both; they fail in different ways.

**(G) Gradient.** `g_epi = ∇_h U_epi`, `g_ale = ∇_h U_ale`, by autograd through the `K` lens heads
only — no backward pass through the model. Input-specific.

**(S) Posterior-stratified mean difference.** On held-out natural text, compute `(U_epi, U_ale)` at
every token. Then

```
v_epi = mean(h | U_epi top tercile) − mean(h | U_epi bottom tercile)
```

computed **within each `U_ale` tercile** and averaged, so the aleatoric level is balanced. `v_ale` is
the mirror image. A difference of real activations, so it stays on the manifold. Static (one vector
per layer).

**Isolation.** The two raw directions may overlap. Use the orthogonalised versions as the primary
handles:

```
g_epi⊥ = g_epi − (g_epi · ĝ_ale) ĝ_ale        (to first order: moves U_epi, holds U_ale fixed)
g_ale⊥ = g_ale − (g_ale · ĝ_epi) ĝ_epi
```

**What the gradient direction means, stated honestly.** Lens members disagree most along directions
the reference corpus constrained least. So *raising* `U_epi` adds energy in rarely-used directions,
and *lowering* it shrinks them. Whether the model's later layers read those directions is exactly
the question (H7). Construction (S) does not have this bias, which is why both are run.

**What Phase A adds.** Two things change how these directions should be built:

1. `U_epi` in nats is suppressed whenever the distribution is peaked, so its gradient is largely a
   "flatten the distribution" direction — control C2 under another name. Build the handles from an
   entropy-free disagreement measure as well (`D_z`: spread of the members' logits over the top
   tokens, see `experiments/step4b_sharpness_check.py`), and keep the balanced stratification.
2. On a 36-prompt panel, lens disagreement in logit space is about 2.6× **larger** for known facts
   than for fictitious entities from layer 18, where the answer is retrieved. If that holds up, the
   lens posterior measures how unusual a state is, and a retrieved fact is an unusual state. The
   "lowering it strips out the unfamiliarity marker" story is then backwards.

### 3.3 Actuator

At layer `l`, prediction position, replace `h_l ← h_l + η · d` with a forward hook, then let the
forward pass continue. `d` is a unit-norm direction from §3.2 or a control from §3.4.

**Equal-effect design.** Do not compare directions at equal `η` or equal norm. For each prompt and
direction, choose `η` by bisection so that

```
KL( p_L^steered ‖ p_L^clean ) = κ,      κ ∈ {0.05, 0.2, 0.5, 1.0} nats
```

Every direction then changes the output by the same amount; the question is *what* it changes. This
removes "the bigger push had the bigger effect" as an explanation.

**Circularity rule.** The lens defines the direction, so the lens reading *at the steered layer*
moves trivially. It is never an outcome. Outcomes are the model's real output and independent
read-outs only (§3.5).

### 3.4 Controls and baselines

| | Direction | Purpose |
|---|---|---|
| C1 | Random unit vector in the same top-`p` subspace | Null band for every outcome |
| C2 | Total entropy: `∇_h H[p̄]` from one mean lens, and the (S)-style version stratified on `U_tot` | Tests H10 — does the posterior add anything |
| C3 | Supervised known/unknown: mean difference between fictitious-entity and known-entity prompts | The published kind of direction; cosine and behaviour comparison |
| C4 | Gradient of Mahalanobis distance in the PCA space | "Isn't this just atypicality?" (mirrors S4) |

### 3.5 Prompt sets and outcomes

Four constructed sets, about 200–300 prompts each, sharing templates:

- **KNOWN** — facts the unsteered model gets right top-1 (filter per model).
- **FICT** — the same templates with fictitious entities.
- **ENUM** — prompts with an enumerable valid set of single-token answers ("A month of the year
  is", …), at least four valid answers each.
- **CONFLICT** — KNOWN prompts preceded by one in-context statement asserting a different object.

Base models do not abstain unprompted. KNOWN and FICT are therefore wrapped in a few-shot frame that
contains both answered examples and examples answered `Unknown`, which gives the model an
abstention option to put probability on.

| | Outcome | Measured on |
|---|---|---|
| O1 | Abstention mass: `P(Unknown)` | KNOWN, FICT |
| O2 | Gain: log-odds shift toward the in-context object, with vs without the statement | CONFLICT |
| O3 | Probability of the correct object | KNOWN |
| O4 | Mass on the valid set, and entropy within it | ENUM |
| O5 | Fabrication: largest probability on a specific non-`Unknown` answer | FICT |
| O6 | Lens trajectories at layers *after* the steered one (secondary) | all |

### 3.6 Pre-registered predictions

Write this table into the repo with a timestamp before the first steering run
([`04-experiments.md`](04-experiments.md) reporting standards).

| Intervention | O1 abstain | O2 gain | O3 correct | O4 valid mass | O4 within-valid entropy | O5 fabrication |
|---|---|---|---|---|---|---|
| epistemic ↑ on KNOWN | ↑ | ↑ | ↓ | | | |
| epistemic ↓ on FICT | ↓ | ↓ | | | | ↑ |
| aleatoric ↑ on ENUM | ≈ | ≈ | | ≈ | ↑ | |
| aleatoric ↓ on ENUM | ≈ | ≈ | | ≈ | ↓ | |
| C2 total entropy ↑ | ↑ | ? | ↓ | ↓ | ↑ | |
| C1 random | ≈ | ≈ | ≈ | ≈ | ≈ | ≈ |

The result is the **interaction**: direction × outcome family. Either row alone is not.

### 3.7 Analysis

- Effect sizes with bootstrap confidence intervals over prompts; mixed-effects models with prompt
  and template as random effects.
- At least 5 seeds for the lens ensemble; report variance.
- Per layer: `cos(g_epi, g_ale)`, `cos(G, S)` for each handle, and `cos` of each with C3.
- Dose-response in `κ`, not a single operating point.

---

## 4. Gates and kill criteria

Continues the numbering in [`07-risks.md`](07-risks.md).

| Gate | After | Proceed if | Else |
|---|---|---|---|
| **G6** | Direction diagnostics (no intervention) | Median `\|cos(g_epi, g_ale)\| < 0.7` at three or more layers | Use only the orthogonalised handles; if those are degenerate too, **stop** — this is H0 failing in gradient form |
| **G7** | Pilot (3 probe prompts + 50 per set) | The epistemic direction, in either construction, moves O1 or O2 outside the C1 band in at least one layer range | Write the negative note (F4) and return to the measurement programme |
| **G8** | Full experiment | The direction × outcome interaction is significant, and C2 does not show it | Take the matching fallback below |

**Fallbacks, decided in advance:**

- **F1 — only (S) works.** Report gradient inertness as a finding about low-variance directions; the
  paper uses posterior-stratified directions.
- **F2 — epistemic works, aleatoric does not separate.** A single label-free known/unknown handle,
  compared against C3. Smaller paper.
- **F3 — epistemic direction ≈ C3** (high cosine, same behaviour). Reframe as label-free recovery of
  the published direction, plus causal evidence for R2.
- **F4 — nothing is read.** Short negative result: lens-posterior uncertainty is not causally used
  by the model. The README caveat becomes a finding, and the main programme retreats to the
  "readability" claim.

---

## 5. Plan

Durations are estimates in working days, not measurements.

| Phase | Work | Model | Days | Ends at |
|---|---|---|---|---|
| **0** | Full-text read of the papers in §8 marked *read first*; write the pre-registration table | — | 1, in parallel | — |
| **A** ✅ | Sensor: streaming statistics, ridge lens, chunked bootstrap `K=16`, decomposition, eyeball test. **Done 2026-11-10: G0 passes; eyeball test 1 of 3** | `pythia-410m` | done | **G0** |
| **A′** ✅ | S0/G1 on held-out text: `U_epi`, `U_epi/U_tot`, `D_h`, `D_z` against `U_ale`, per layer. **Done 2026-11-10 on 49,152 positions: G1 passes; disagreement predicts lens reading error, and is anti-correlated with the model's own uncertainty** | `pythia-410m` | done | **G1** |
| **B** | Direction diagnostics: gradients, (S) vectors, cosines per layer, share of gradient norm by principal component | `pythia-410m` | 1 | **G6** |
| **C** | Steering harness: residual hook, equal-KL bisection, outcome code; pilot on the 3 probe prompts and 50 prompts per set | `pythia-410m` | 2 | **G7** |
| **D** | Full experiment: refit lens, build and filter the four prompt sets, layer sweep, all controls | `pythia-1.4b` | 4 | **G8** |
| **E** | Robustness (seeds, `p`, lens corpus, second model) and a workshop-length draft | see below | 5 | draft |

"Is this alive?" is answered at the end of Phase C, about six working days in. Phase A is shared
with the main programme, so nothing is wasted if S11 stops at G6 or G7.

**Second model for Phase E — two options:**

- `pythia-2.8b` — same family, cheap, tests scale.
- `gemma-3-12b-it` — a chat model that abstains in words, with Gemma Scope 2 residual SAEs on disk
  (layers 12, 24, 31, 41) as an independent read-out of known/unknown-entity features. Stronger
  evidence, but needs about 24 GB, which is above the 15% cap in `guard.py`.

### Code to write

Follows the layout in [`05-compute-and-infra.md`](05-compute-and-infra.md).

```
src/bayeslens/stats.py            streaming XᵀX, XᵀY in chunks            (Phase A)
src/bayeslens/lens/ensemble.py    bootstrap ridge lens                    (Phase A)
src/bayeslens/uncertainty.py      decomposition, float64                  (Phase A)
src/bayeslens/steer.py            directions, hook, equal-KL bisection    (Phases B–C)
experiments/s11a_directions.py    diagnostics → G6
experiments/s11b_pilot.py         pilot → G7
experiments/s11c_main.py          full experiment → G8
data/prompts/{known,fict,enum,conflict}.jsonl
```

---

## 6. Compute and data

Checked on 2026-11-10.

| Item | State |
|---|---|
| `pythia-410m` | On disk (872 MB). Runs on CPU if the GPU is busy |
| `pythia-1.4b` | Not on disk; about 3 GB to download |
| `gemma-3-12b-it` | On disk (23 GB) |
| `pile-10k` | On disk (32 MB); enough for lens fitting plus a held-out split |
| Fact source for KNOWN | Not on disk; a small download or hand-built templates |
| Environment | `.venv` works: torch 2.13.0+cu130, transformers 5.14.1 |
| GPU | Idle at the time of the check; about 43 GB held by other jobs |

Everything through Phase D fits inside the `guard.py` limits. Lens statistics with `p = 256` are a
few GB of RAM. Nothing is written to disk except results.

---

## 7. Risks specific to S11

Numbered to continue [`07-risks.md`](07-risks.md); merge there if this proposal is adopted.

- **R11 — Inert or off-manifold directions.** The gradient points into low-variance directions the
  model may ignore. *Mitigation:* PCA-restricted lens, construction (S), the `p` sweep. *Detection:*
  G7.
- **R12 — The two handles are the same direction.** *Mitigation:* orthogonalised handles;
  balanced stratification in (S). *Detection:* G6.
- **R13 — The epistemic direction is the published abstention direction.** *Mitigation:* none
  needed; measure it (cosine with C3) and take F3 if so.
- **R14 — Circularity.** The lens is both sensor and source of the actuator. *Mitigation:* the rule
  in §3.3; outcomes come only from the real output and independent read-outs.
- **R15 — The abstention frame drives the result.** `P(Unknown)` depends on the few-shot frame.
  *Mitigation:* two or more frame variants; O2 and O4 do not depend on the frame at all.
- **R16 — Small model knows too little.** `pythia-410m` is marginal on facts. *Mitigation:* it is
  used only for mechanics (Phases A–C); the result comes from `pythia-1.4b`.
- **R17 — Scooped.** Steering work on confidence and abstention appears monthly. *Mitigation:* the
  aleatoric arm and the equal-effect design are the parts least likely to be duplicated; ship a
  workshop paper as soon as G8 passes.

---

## 8. Prior art and novelty status

**Verification status: everything below is `[SNIP]`** — web-search snippets and abstracts gathered
on 2026-11-10, about 40 searches, no full texts read. By this project's standing rule none of it may
be cited as prior art until read in full. Entries marked *read first* are Phase 0.

**Already published — do not claim:**

| Work | What the snippet says | Relevance |
|---|---|---|
| Ferrando et al., *Do I Know This Entity?* (arXiv 2411.14257, ICLR 2025) — *read first* | SAE known/unknown-entity latents steer a model to refuse on known entities or hallucinate on unknown ones | The behavioural effect behind H7/H9 with a different direction; source of C3 |
| Bakos et al., Findings of EMNLP 2026 (2026.findings-emnlp.1324) — *read first* | A PCA axis ordering abstain / hallucinate / correct; steering along it shifts outcomes | Same |
| *Language Models Can Coarsely Modulate Entropy Under Instruction* (ICML 2026) — *read first* | A linear direction causally modulates output entropy | Prior art for C2 |
| *Two Refusals or One?* (ICML 2026) | Safety refusal and epistemic abstention use different directions | Supports separate handles in general |
| *The Confidence Manifold* (arXiv 2602.08159) | A learned correctness direction, causally validated | Supervised neighbour |
| Entropic Activation Steering (arXiv 2406.00244) | Steers an agent's uncertainty over actions | Uncertainty steering precedent |

**Probed but not steered, as far as the snippets show:**

| Work | What the snippet says |
|---|---|
| Ahdritz et al., *Distinguishing the Knowable from the Unknowable* (arXiv 2402.03563) — *read first* | Probes separate epistemic from aleatoric tokens using a larger model as reference |
| *Mind the Ambiguity* (arXiv 2601.17284) | Ambiguity is linearly separable in activations; probe only |
| *Uncertainty as Feature Gaps* (arXiv 2510.02671, ICLR 2026) | Epistemic term bounded by hidden-state feature gaps; read-only |

**Cautions for the method:**

| Work | What the snippet says |
|---|---|
| *The Shape of Beliefs* (arXiv 2602.02315) | Plain linear steering pushes off-manifold; manifold-respecting interventions behave better |
| arXiv 2605.05715 | Failure signals are decodable but not corrected by fixed residual-stream steering |
| *Predicting Where Steering Vectors Succeed* (arXiv 2604.15557) | The raw logit lens predicts steering effectiveness per layer better than the tuned lens |
| arXiv 2603.25052 | Verbalized confidence is nearly orthogonal to the accuracy direction |

**Not found** (a search result, not proof of absence):

1. Steering directions derived from a posterior over a lens or probe, without labels.
2. Steering epistemic and aleatoric uncertainty separately, with a behavioural dissociation.
3. A comparison of directions at matched effect on the output distribution, for uncertainty.

OpenReview could not be searched for ICLR 2027 submissions. Do that before any public claim.

---

## 9. What this changes in the programme, and what it does not

- **Changes:** adds H7–H10, G6–G8, R11–R17 and experiment S11. Gives the programme a causal answer
  to R2 before S1/S2.
- **Does not change:** Phase 0, gates G1/G2, the frequency and implantation anchors. S11 needs
  Phase 0 and nothing else.
- **Open decision:** whether S11 is the workshop paper (D-08) or the mechanism section of Paper 2.
  Decide after G7.
- **Natural extension:** D14 in [`06-speculative-directions.md`](06-speculative-directions.md)
  (implanted facts and the exchange rate with in-context evidence) supplies ground truth for the
  same outcomes and lets steering be reported in units of training exposures.

---

## 10. Dual-use note

Lowering epistemic uncertainty to induce confident fabrication is reported here as a finding. It
needs white-box access to activations. No claim is made about robustness against a model trained to
defeat the read-out; that would need its own adversarial evaluation.
