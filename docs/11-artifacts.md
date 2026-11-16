# Artifacts: by-products worth keeping

**What this is.** Results and ideas that came out of Phase A, S0 and S1 on `pythia-410m` and
survive the failure of gate G2. **Judged on 2026-11-10 as not interesting enough to lead a paper,
and still valuable** (Artem's call after S1). Nothing here is scheduled. Each entry says what was
found, how solid it is, why it is not a headline, why it is kept, and the cheapest next step for
whoever picks it up.

The claims these replace — lens disagreement as the model's epistemic uncertainty, and N3/N4 as
lead contributions — are unsupported on `pythia-410m`. See the third and fourth entries of
2026-11-10 in [`00-research-log.md`](00-research-log.md).

**Conventions.** All numbers are from `pythia-410m` with the K=16 bootstrap ridge lens, run on
CPU; ranges are over layers 8–20; correlations are Spearman. "Disagreement" means the spread among
the 16 lenses: `U_epi` (nats), `U_epi/U_tot`, `D_h` (spread of the predicted final state) and `D_z`
(spread of the logits). Prior art for every entry is unchecked beyond snippets `[SNIP]`: none of
this may be called new until the full-text reads in [`01`](01-related-work-and-novelty.md) §7 are
done.

| | Artifact | Kind | How solid | Cheapest next step |
|---|---|---|---|---|
| **A1** | The lens posterior predicts where the lens misreads the model | Association, confirmed three times; not a case for an ensemble; a method note about baselines and error measures | The norm of one translator's estimate gives most of the flag's gain, confirmed by a rule fixed in advance on untouched text and in a second lens; much of every KL gain is the model's own entropy among the kept positions (exploratory); as a flag of the model's own top-1 error the norm and the ensemble add little beyond the baseline (registered, 2026-11-16, note §6 item 2); one model | Drafted in [`12`](12-negative-methods-note.md) |
| **A2** | Disagreement is higher where the model commits or is right | Tested in A4f: present without model-output controls, substantially attenuated by them | No registered signal beyond the model's confidence | **Closed 2026-11-16**, as explained by the model's own confidence |
| **A3** | The uncontrolled frequency test passes for a trivial reason | Negative result and method notes | Solid, one model | Drafted in [`12`](12-negative-methods-note.md) |
| **A4** | One experiment that decides A2 and re-tests the original claim | Run 2026-11-15 as A4f (few-shot): **NOTHING** | Robust to the registered exclusions; one model, one demonstration set | Written up in [`12`](12-negative-methods-note.md) §3.8 |

---

## A1 — The lens posterior predicts where the lens misreads the model

**Finding.** With lens entropy (`U_ale`) held fixed, disagreement predicts the lens's own reading
error `KL(model ‖ lens)` at every layer from 8 to 20, on 49,152 held-out positions: `U_epi` +0.20
to +0.30, `D_h` +0.25 to +0.32, `D_z` +0.23 to +0.30. Holding the model's output entropy fixed as
well makes it stronger (+0.24 to +0.46). The ranking of positions is stable across two bootstrap
constructions (0.92–0.96). Source: S0, third log entry of 2026-11-10.

**It is not only leverage (added 2026-11-11, exploratory).** Leverage is the distance of a state
from the lens's fitting data, and costs one matrix product instead of 16 lenses. With lens
entropy, leverage and token rarity all held fixed, disagreement still predicts reading error, on
natural text and on the S1 fact prompts:

| Text | `U_epi` | `U_epi/U_tot` | `D_h` | `D_z` | Layers passing, of 13 |
|---|---|---|---|---|---|
| Natural text, 49,152 positions | +0.20 | +0.17 | +0.30 | +0.24 | 13 for every measure |
| Fact prompts, last subject token | +0.24 | +0.30 | +0.39 | +0.33 | 13 for every measure |
| Fact prompts, last prompt token | +0.14 | +0.20 | +0.16 | +0.16 | 10 to 12 |

- **Leverage alone is a weak flag on natural text.** With lens entropy held fixed it predicts
  reading error at +0.06 to +0.13 at layers 8–16 and +0.20 to +0.31 at layers 17–20. On the fact
  prompts it does better (+0.32 and +0.27).
- **Through layer 16 the ensemble contains what leverage knows.** With `D_h` held fixed as well,
  leverage turns negative on natural text (−0.18 to −0.07). At layers 18–20 it keeps +0.10 to
  +0.18, and there `D_h` and `D_z` lose more than half of their own association (`D_h` +0.18,
  +0.14, +0.10). `U_epi` is unaffected by depth (+0.19 to +0.22 at every layer).
- **Status.** Exploratory: the passing rule was written before each run, but after A1 was known.
- **A limit, from S5a.** Where the model copies an answer from the prompt, disagreement did not
  track `KL(model ‖ lens)` at layers 14–17 (−0.07 to −0.14, against +0.28 to +0.41 for the bare
  prompt). It still tracked the error of the lens's estimate of the final state (+0.37 to
  +0.55). Third log entry of 2026-11-11.

Sources: `experiments/a1_leverage.py`, `experiments/s0_leverage.py`,
`experiments/a1_leverage_s0.py`; first and second log entries of 2026-11-11.

**Used as a flag (added 2026-11-11, rule fixed in advance).** Discard the 20% of held-out
natural-text positions a flag scores as riskiest and measure the KL left. A baseline flag (lens
entropy, top probability, leverage, token rarity) leaves 80% to 95% of it; with disagreement
added, 74% to 88%; a perfect flag, 53% to 68%. The gain over the baseline is 5.9% to 8.2% at all
13 layers, which meets the rule ("useful": 5% at 7 layers).

- **`D_h` alone gets most of it** (5.0% to 8.1%), and `D_h` needs no unembedding.
- **It is specific to KL.** With cross-entropy as the error the gain is 0.2% to 1.9%. For
  top-token mismatch between lens and model it is 0.2% to 1.0%.
- **Transfer is uneven.** Fitted on natural text and applied unchanged, the flag still helps on
  bare fact prompts. Where the model is told the answer it removes almost nothing at the last
  token through layer 17.
- **Not yet a confirmation.** The positions are the ones A1 was found on, and the baseline uses
  the ensemble's own entropy, not a single translator's.

Source: `experiments/a1_utility.py`, fourth log entry of 2026-11-11.

**Confirmed on fresh text, by rules fixed in advance (added 2026-11-11).** 21,216 positions from
884 held-out windows that no experiment had used.

- **The flag fitted on the earlier positions, applied unchanged: "confirmed".** Gain 5.8% to
  8.0% at all 13 layers.
- **Against a single translator's own entropy, top probability and margin: "useful".** Gain
  5.6% to 8.3% at all 13 layers. The single translator's reading is nearly the ensemble's, so
  this is close to a second run of the first test.
- **Still specific to KL.** Cross-entropy 0.0% to 1.7%; top-token mismatch 0.2% to 1.4%.

**The gain is mostly the norm of the estimate (added 2026-11-11, exploratory, after the results
were seen).** A single translator produces an estimate of the final state; the norm of that
estimate is free. `D_h` is the raw spread among the 16 lenses divided by it.

| Added to the single-translator baseline | Gain at 20% rejection | Layers passing, of 13 |
|---|---|---|
| The four disagreement measures | 5.6% to 8.3% | 13 |
| The norm of the estimate | 4.7% to 8.4% | 12 |
| The raw spread | −0.7% to 1.3% | 0 |
| The four measures, when the norm is already in | 0.3% to 1.6% | 0 |

- **The claim that an ensemble is useful for flagging lens error is withdrawn.**
- **Some association is left.** With the norm held fixed, disagreement still predicts KL at
  +0.03 to +0.19 on natural text (+0.08 to +0.34 before), and at the last token of fact prompts
  it barely changes (+0.21 to +0.17). At the subject token of fact prompts it goes from +0.36 to
  +0.07.
- **The norm was not a result at this point.** It was picked after the data were seen, and it
  works only inside the fitted baseline (alone it is a poor flag at depth). The test on new
  text is the next block.

Sources: `experiments/a1_fresh_measure.py`, `a1_fresh_analysis.py`, `a1_fresh_explore.py`; sixth
log entry of 2026-11-11.

**The norm confirmed on untouched text and in a second lens, by rules fixed in advance (added
2026-11-12).** 21,216 positions from 398 documents that no fit and no experiment had read. The
risk models were fitted on the earlier fresh positions and applied unchanged. A second ensemble
was trained on the tuned-lens KL objective at layers 8, 14 and 19, with the same text and the
same bootstrap draws.

| Gain at 20% rejection | Ridge lens, frozen, layers 8–20 | Label by the rule |
|---|---|---|
| The norm, added to the single-translator baseline | 4.3% to 8.0% | "confirmed" (11 of 13 layers) |
| The four disagreement measures, when the norm is already in | 1.0% to 2.7% | "adds nothing material" |
| The four measures, without the norm | 5.8% to 8.2% | "useful" (13 of 13) |

| Gain at 20% rejection, cross-fitted on the new text | Ridge 8, 14, 19 | KL-trained 8, 14, 19 |
|---|---|---|
| The norm | 6.5%, 5.5%, 7.3% | 3.1%, 5.4%, 9.8% |
| The ensemble beyond it | 0.9%, 2.3%, 2.4% ("adds a little") | 4.9%, 1.9%, 1.4% ("adds nothing material") |

- **The ensemble's gain beyond the norm is small and probably not zero** in the ridge lens: the
  interval is above zero at 9 of 13 layers and below 5% at all 13.
- **Layer 8 of the KL-trained lens is an exception to its label.** The norm is weak there and
  the ensemble adds 4.9% [2.6, 7.6].
- **The KL-trained lens is not the published tuned lens.** One pass over 0.5 million positions
  with Adam; it reads better than the ridge lens at all three layers.

**What the KL gains are made of (added 2026-11-12, exploratory; the first split was Codex's).**
KL is cross-entropy minus the model's output entropy. The KL left among the kept positions can
fall because the lens's cross-entropy is lower there, or because the model is less certain
there.

- **The norm, ridge lens:** lower cross-entropy accounts for most of the gain only at layers
  12–16 (62% to 77%). At layers 8–11 it accounts for 6% to 27%. At layers 19 and 20 the
  cross-entropy left gets worse.
- **The KL-trained lens:** no addition lowers the cross-entropy left, at any of the three
  layers. With the model's output entropy given to both sides, the layer-8 gain of the ensemble
  is 0.4% [−0.9, 1.8].
- **The ensemble beyond the norm, ridge lens:** this small gain is mostly cross-entropy, 1.1%
  to 1.7% at layers 8–18.
- **With cross-entropy as the error to be flagged,** no single addition gains 2% in either
  lens.
- **This is an arithmetic split of a real KL gain.** The flags never see the model's output
  entropy.

Sources: `experiments/a1_norm_train.py`, `a1_norm_measure.py`, `a1_norm_analysis.py`,
`a1_norm_explore.py`, `a1_norm_explore2.py`; log entry of 2026-11-12.

**Why it is not a headline.** It is a statement about the lens, not about the model. It is the
fallback "readability" claim of [`07-risks.md`](07-risks.md) R2 and direction D9 in
[`06`](06-speculative-directions.md), and correlations of 0.2 to 0.4 are modest. It is one model
and two ways of building the lens. Whether it is new is unchecked. Since the sixth entry of
2026-11-11 it is also not an argument for building an ensemble, and since 2026-11-12 the gain
is known to depend on taking KL as the error.

**Why keep it.** As a negative result with two method notes:

- **Test the denominator alone.** A spread normalised by the norm of the estimate looked useful
  through three pre-registered tests, and the norm was doing most of the work.
- **Split a KL gain into its two parts.** A flag can lower the KL left by keeping the positions
  where the model is unsure, without the lens being any closer in cross-entropy.

**Next step.** Written up with A3 as a draft in
[`12-negative-methods-note.md`](12-negative-methods-note.md) (2026-11-13). No further experiment on the flag is planned: a control for
the one-pass training of the second lens and a sweep over earlier layers were considered and
dropped on 2026-11-12. What is left of the signal points to A2. The nearest papers were read on
2026-11-14 ([`01`](01-related-work-and-novelty.md) §8): nothing found pre-empts the finding, and
*Confidence Regulation Neurons* (arXiv 2406.16254) already links the residual norm, the final
LayerNorm and confidence, at the last layer only. That is not yet a claim of novelty.

---

## A2 — Disagreement is higher where the model commits or is right

**Finding.** The sign is the opposite of the epistemic reading, and it is the same in three
experiments of different design:

- **Phase A panel, 36 prompts.** Entropy-free disagreement is larger for known facts than for
  fictitious entities.
- **S0, 49,152 positions of natural text.** Entropy-free disagreement falls as the model's output
  entropy rises: `U_epi/U_tot` −0.57 to −0.33, `D_h` −0.54 to −0.32, `D_z` −0.57 to −0.45. Token
  rarity does not explain it.
- **S1, 1,525 facts.** With subject-token rarity held fixed, disagreement rises with the subject's
  frequency (+0.08 to +0.19) and with subject–object co-occurrence (+0.08 to +0.18). It is higher
  on facts the model answers correctly: `U_epi/U_tot` +0.10, `D_h` +0.14, `D_z` +0.14.

- **S5a, 1,525 facts with the answer put in the prompt (2026-11-11).** Mixed. Against a sentence
  about another subject, disagreement is higher when the model is told at layers 8–13 and lower
  from layer 16. Against the bare prompt it is higher at layers 8–20. So the sign depends on
  depth and on what the comparison is.

- **S5b, 454 unused facts (2026-11-11).** The S5a pattern replicates. A statement about the
  subject raises disagreement at the last token around layers 10–13 whether it is true or false,
  and it falls at depth even after a sentence that only mentions the subject, under which the
  model retrieves nothing. The changes are about 20%, and part of the fall is the norm of the lens's estimate
  rather than its spread. So this is a response to the prompt, not to being right.

**Why it is not a headline.**

- Beyond the model's own output entropy the effect is small: +0.06 to +0.08 in S1, on 105 correct
  facts.
- It was found after the pre-registered reading failed, so it is exploratory.
- On in-distribution text nothing predicted the model's loss beyond its own output entropy
  (|ρ| ≤ 0.012), so any detector built on this has to be tested on facts or out of distribution.
- There is no mechanism. "Committed states are unusual for the lens" is a guess.

**Why keep it.** A detector does not care about the sign; gate G4 asks only for signal beyond
`U_tot`. If it is real, it also means lens readings degrade exactly where the model does its most
specific computation, which matters to anyone who relies on them.

**Next step.** A4.

---

## A3 — The uncontrolled frequency test passes for a trivial reason

**Finding.** With nothing held fixed, `U_epi` falls with subject frequency and `U_ale` does not
(−0.14 against −0.02). That is the pass condition of getting-started Step 5 word for word. Holding
subject-token rarity fixed reverses it (`U_epi` +0.08, `U_ale` −0.21), and the number of subject
tokens alone does the same (+0.07, −0.20). Rare subjects are longer (ρ = −0.63), and longer
subjects raise disagreement on their own. Source: S1, fourth log
entry of 2026-11-10.

Three method notes from the same runs:

- **Calibration removes a cheap test.** On in-distribution text the model is calibrated, so its
  loss cannot separate an internal uncertainty signal from the model's own output entropy.
- **Subject frequency is a poor proxy for knowledge.** It did not predict what the model knows
  (+0.04, interval −0.01 to +0.10). Co-occurrence did (+0.19).
- **Co-occurrence counts need care.** The infini-gram API's default settings return zero for pairs
  that do co-occur, and at its widest settings 26% of the pair counts are still estimates.

**Why it is not a headline.** It is a negative result and a confound, on one model that knows 7%
of the facts.

**Why keep it.** Any study that grounds a lens- or probe-based uncertainty measure in entity
frequency can produce this false pass. It is the substance of the negative-results note described
under Fallbacks in [`08-one-week-sprint.md`](08-one-week-sprint.md), and it needs no further
compute.

**Next step.** Written up as a draft in
[`12-negative-methods-note.md`](12-negative-methods-note.md) §3.3 and §4.1 (2026-11-13). It would
be stronger with the same confound shown on a second model, which A4 gives for free.

---

## A4 — One experiment that decides A2 and re-tests the original claim (not run)

> **2026-11-15: run as A4f with few-shot prompts; verdict NOTHING (note §3.8).** First stopped at its gate. Specified in `experiments/a4_*.py` and gated on
> `pythia-1.4b`: 10.1% of 1,979 facts correct (needed 15%), four informative relations (needed
> five). The lens fit and measurement were not run. See the log entry of 2026-11-15. The design
> below is kept as written.

**Question.** On a model that knows a useful share of the facts, does disagreement separate known
from unknown facts beyond the standard baselines, and in which direction?

**Design.**

- **Model:** `EleutherAI/pythia-1.4b`. It is Pile-trained, so the fact set, templates and counts
  from S1 are reused unchanged. About 1,500 unused PopQA facts in the place relations are
  available as a confirmation set.
- **Comparison:** facts the model answers correctly against facts it does not, matched within
  relation on the number of subject tokens, read at the last prompt token.
- **Baselines:** the model's output entropy and top probability, lens entropy (`U_tot`), and the
  leverage of the state.
- **Check first:** the model must be right often enough for the comparison to mean anything, and
  co-occurrence must predict being right. If not, stop there.
- **Reading rule:** fixed before the run, with the S0 and S1 thresholds (partial ρ of 0.10, the
  interval excluding zero, at 7 or more of layers 8–20).

| Outcome | Meaning | Then |
|---|---|---|
| Lower on known facts, beyond the baselines | The epistemic reading holds on a model that knows things | Reopen S1, S2 and the steering proposal |
| Higher on known facts, beyond the baselines | A2 is real | A2 becomes a paper lead; compare with standard detectors (S6) |
| Nothing beyond the baselines | Disagreement says nothing usable about knowledge | Stop; write up A3 and keep A1 as a tool |

**What it needs.** The model download (about 3 GB) and new lens statistics. The `pythia-410m`
statistics take 4.6 GB at width 1024; at width 2048 expect roughly four times that, which is an
estimate. The project is at 13.1 GiB of its 15 GiB cap, so either the cap is raised or the 410m
statistics are moved off the machine. CPU time is not estimated. **Not started; it needs Artem's
go-ahead.**
