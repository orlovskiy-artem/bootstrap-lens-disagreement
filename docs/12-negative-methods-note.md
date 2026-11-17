# Bootstrap lens disagreement on `pythia-410m`: limits of an epistemic interpretation

**Negative results and four method notes from a bootstrap ensemble of lens translators.**

**Status.** Final, 2026-11-16: the programme is closed and no further experiments are planned.
History of the draft:
- First drafted 2026-11-13, for private technical feedback.
- §7 and two citations revised 2026-11-14.
- §3.8, on a second model, added 2026-11-15.
- The corrected subject-position run (§3.8), the model-error test (§6 item 2) and the last
  four sources (§7) added 2026-11-16.

All computation was on CPU. Nothing here is claimed as new. The nearest papers have been
read to the extent given in §7. Three labels mark how each result was obtained:

- **Registered:** the pass rule was written before the run.
- **Secondary:** computed by the same script, outside the rule.
- **Exploratory:** added after results were seen.

Where each number comes from is in §8.

---

## Summary

A tuned lens reads a next-token prediction out of an intermediate layer through one learned
affine map per layer, the translator. We replaced the single translator with a bootstrap
ensemble of 16 and asked whether the disagreement among its members can be read as the model's
epistemic uncertainty at each layer. On `pythia-410m`, none of three tests met its criterion
for supporting that reading. One came out with the opposite sign, one is uninformative by its
own check, and one is mixed.

- **The measure passes its basic checks.** It passes the rank-degeneracy check against the
  entropy of the reading (rank correlation 0.47 to 0.76; the rule failed it at 0.9) and ranks
  positions similarly under the two bootstrap constructions tested (0.92 to 0.96).
  (Registered.)
- **On natural text the association has the opposite sign to the registered prediction.** With
  the entropy of the reading held fixed, more disagreement goes with a lower loss of the model
  at all 13 layers tested. (Registered.)
- **The entity-frequency test fails.** With the subject's tokens controlled for, no measure
  falls as the subject becomes more frequent in the training data. The uncontrolled pattern
  passes, and adjusting for the number of subject tokens alone reverses it. The model rarely
  answers these facts, so the test is weak. (Registered rule; the length-only adjustment is
  exploratory.)
- **Disagreement responds strongly to the structure of the prompt.** Stating the answer changes
  it by about 20% at the median. A false statement reproduces the pattern, and a sentence that
  puts the subject in another role reproduces the late fall without improving the measured
  retrieval. (Registered endpoints, on facts no earlier experiment had used.)
- **Disagreement does predict the lens's own error,** KL(model ‖ lens). As an error flag for
  the ridge lens, though, adding the norm of one translator's estimate to a fitted
  single-translator baseline captures most of the gain, and disagreement adds a further 1.0% to
  2.7%. (Registered.)
- **Higher model entropy among the kept positions accounts for much of the KL gain.** KL is
  cross-entropy minus the model's output entropy. For the norm in the ridge lens, lower
  cross-entropy accounts for most of the gain only at layers 12 to 16. In a second, KL-trained
  lens no comparison lowers cross-entropy in point estimate. (Exploratory.)
- **A small positive effect survives.** The ridge ensemble's gain beyond the norm is mostly
  lower cross-entropy: 1.1% to 1.7% at layers 8 to 18. (Exploratory.)
- **On `pythia-1.4b`, with few-shot prompts, no measure separates answered from unanswered facts
  by the registered criterion.** Under the model's output entropy and top probability, the
  lens entropy, leverage, the estimate norm and subject length, the verdict is NOTHING. It holds
  without answers copied from the demonstrations, without facts whose answer overlaps them, and
  without any single relation. Without the model-output controls, disagreement is higher on
  answered facts; adding the model's entropy alone attenuates that substantially. (Registered;
  the attenuation is exploratory.)

Four method notes follow from these results (§4):

1. Check an entity-frequency result for sensitivity to subject length in tokens.
2. Test the numerator and the denominator of a normalised spread separately.
3. Split a KL gain into cross-entropy and model entropy, and hold the model's output entropy
   fixed before reading an association with its loss.
4. Give a rule that scores a gain over a baseline an absolute condition as well.

---

## 1. The claim under test

Give each layer a set of translators instead of one. Each layer then yields a set of next-token
distributions `p_k`, and the usual decomposition splits the entropy of their average into two
parts:

```
H[ mean_k p_k ]   =   mean_k KL( p_k ‖ mean_k p_k )   +   mean_k H[ p_k ]
     U_tot                       U_epi                        U_ale
```

`U_epi` is zero when the translators agree and grows when they disagree about the next token.
The hypothesis was that `U_epi`, traced across layers, is the model's epistemic uncertainty:
high where the model lacks knowledge and low where it has it.

The ensemble is over the lens, not over the model. `U_epi` measures disagreement among
bootstrap-fitted translators. Whether that is a calibrated measure even of how reliably a layer
can be read is an empirical question, and reading it as the model's own uncertainty had to be
earned by experiment. Three tests were set for that (§3.2 to §3.4). None met its criterion for
supporting the reading.

---

## 2. Setup

**Model.** `EleutherAI/pythia-410m`: 24 blocks, width 1,024, trained on the Pile.

**Notation.** `h_0` is the embedding state, `h_l` the residual state after block `l`, and
`h_24` the final state before the model's last LayerNorm. The model's output entropy is the
entropy of its next-token distribution at a position. The model's loss is the negative
log-probability it gives the token that actually follows.

**Lens.** For each layer `l`, a full-rank affine map with a skip connection,
`ĥ = h_l + [h_l, 1]·W_l`, where `[h_l, 1]` appends a constant for the intercept. `W_l` is fitted
by ridge regression (relative strength 10^-3) to predict `h_24` from `h_l`. The estimate `ĥ` is
decoded with the model's own final LayerNorm and unembedding. The logit lens, used for
comparison, decodes `h_l` the same way with no translator. This is not the tuned lens of
Belrose et al., whose translators are trained to minimise KL to the model's output; §3.6 adds
an ensemble trained on that objective at three layers.

- **Fitting text:** 1,793 documents of `NeelNanda/pile-10k`, cut into 3,906 windows of 512
  tokens. Fitting used the first 3,904 of them, in 32 chunks of 122 windows: 1.99 million
  positions after exclusions. The last 1,000 documents of a seeded permutation are held out and
  never used for fitting.
- **Ensemble:** 16 members, each fitted on a bootstrap resample of the 32 chunks (17 to 24
  distinct chunks per member). One further translator is fitted on all the data; it is "the
  single translator" below.
- **Why full rank (exploratory side test).** On about 6,000 held-out positions a rank-256 lens
  without the skip was worse than the logit lens at layer 18 (perplexity 237 against 148). The
  full-rank lens with the skip reached 55.9. This test is recorded only in the research log.
- **Quality:** on 16,384 held-out positions the lens's perplexity falls with depth, from 11,210
  at layer 0 to 174 at layer 12 and 12.6 at layer 23. The model's is 10.4. The lens is below
  the logit lens at all 24 layers.
- **Excluded positions:** the first position of every window, and any other position whose
  state norm exceeds 5 times the layer median at any block output before the last. That
  removes 0.46% of positions; besides the first positions these are the end-of-text separator
  and some early newlines. The code's documentation gives their norms as
  30 to 40 times the median at mid depth; the diagnostic output was not kept. Every result
  below is conditional on this exclusion.

**Measures of disagreement.** Four, each computed from the 16 members at one position and
layer:

| Measure | Definition |
|---|---|
| `U_epi` | The mutual-information term of §1, in nats, over the full vocabulary |
| `U_epi/U_tot` | Its share of the total entropy |
| `D_h` | Root-mean-square distance of the members' estimates `ĥ` from their mean, divided by the norm of that mean |
| `D_z` | Variance across members of the logits of the 100 tokens most probable under the ensemble's mean distribution, after each member's mean over those tokens is removed |

"Lens entropy" below means `U_ale`. `U_epi` is small: on the 21,216 positions of test 5 (§3.6)
its median is 0.013, 0.008 and 0.003 nats at layers 8, 14 and 19.

**Conventions.**

- **Layers.** Results are reported for layers 8 to 20, fixed before the first large experiment.
  A rule usually asks for an effect at 7 of those 13 layers.
- **Correlations** are Spearman, across positions. In the fact experiments ranks are taken
  within each relation and then pooled. "Held fixed" means a partial rank correlation, by
  quantile bins or a cubic fit on ranks. That is an adjustment, not a matched comparison.
- **Intervals** are 95%, from resampling documents (text) or facts (prompts).
- **Registration.** Each registered rule was written into the docstring of its script before
  the run, and the log prints the hash of that docstring. A matching hash identifies the rule
  text that was recorded. It does not authenticate the implementation or prove when the rule
  was written.

---

## 3. Results

### 3.1 The measure passes its basic checks (registered)

On 49,152 positions from 543 held-out documents:

- **`U_epi` passes the rank-degeneracy check.** Its rank correlation with `U_ale` is 0.47 at
  layer 8 and rises to 0.76 at layer 20. The rule failed the decomposition at 0.9. A rank
  correlation below 1 does not exclude a nonlinear dependence on entropy.
- **It ranks positions similarly under two bootstraps.** Between the ordinary ensemble and one
  whose members each see 2 of the 32 chunks, the rank correlation of `U_epi` is 0.92 to 0.96.
  Two constructions are not all constructions.

So the measure is stable enough to test. Neither check says what it means.

### 3.2 On natural text the association has the opposite sign to the prediction

The same 49,152 positions. The registered prediction: with lens entropy held fixed, more
disagreement goes with a higher loss of the model.

- **Registered: the association is negative at all 13 layers,** with every interval excluding
  zero: `U_epi` −0.45 to −0.25, `U_epi/U_tot` −0.45 to −0.26, `D_h` −0.44 to −0.28, `D_z` −0.46
  to −0.30.
- **Secondary: with the model's own output entropy held fixed as well, the association is
  small.** The partial rank correlations are at most 0.012 in absolute value, for every measure
  at every layer. The analysis script marks this comparison as outside the rule.
- **Exploratory: three of the measures are higher where the model's output entropy is lower.**
  Rank correlation with that entropy: `U_epi/U_tot` −0.57 to −0.33, `D_h` −0.54 to −0.32, `D_z`
  −0.57 to −0.45. Holding the frequency of the current token fixed leaves this almost unchanged
  (`D_h` −0.52 to −0.32). `U_epi` in nats has a different pattern across depth: −0.27 at layer
  8 and +0.51 at layer 20. With lens entropy held fixed it is negative like the others (−0.53
  to −0.36).

### 3.3 Entity frequency: the registered test fails

1,525 facts from PopQA in 16 relations, each turned into a cloze prompt such as "The capital of
{subject} is". Frequency is the exact count of the subject string in the Pile training set,
from the infini-gram API. The lens is read at the last token of the prompt. Intervals are from
1,000 resamples of facts.

**The rule.** Hold the rarity of the subject's tokens fixed: their number, and the mean and
minimum of their log frequencies in the lens's fitting documents. Then `U_epi` must have a
partial rank correlation with log frequency of −0.10 or below, with the interval excluding
zero, at 7 or more of the 13 layers, and `U_ale` must not track frequency in either direction.

Median partial rank correlation with log frequency over layers 8 to 20:

| Held fixed | `U_ale` | `U_epi` | `U_epi/U_tot` | `D_h` | `D_z` |
|---|---|---|---|---|---|
| Nothing | −0.02 | −0.14 | −0.12 | −0.11 | −0.03 |
| Subject-token rarity (the rule) | −0.21 | +0.08 | +0.15 | +0.15 | +0.19 |
| The above and `U_ale` | — | +0.09 | +0.09 | +0.09 | +0.13 |

- **The rule fails on both halves (registered).** `U_epi` has a median of +0.08 across layers,
  with point estimates from −0.01 to +0.17 and the label "weakly reversed". `U_ale` falls with
  frequency (median −0.21).
- **No measure meets the negative-association criterion after adjustment (registered).**
- **The unadjusted row has the pattern the project's first plan asked for:** "`U_epi` is
  clearly lower for frequent entities, while `U_ale` shows no such gap". See §4.1.
- **The test is weak (registered check).** An eight-token greedy continuation contains one of
  PopQA's accepted answers for 6.9% of the prompts, and the answer's first token is the model's
  top token for 2.5%. Subject frequency does not predict the log-probability of the answer's
  first token (+0.04, interval −0.01 to +0.10), so the rule's own check marks the test as
  uninformative.
- **Secondary: a better proxy gives the same sign.** The count of subject and object within
  1,000 tokens of each other does predict that log-probability (+0.19, interval +0.14 to
  +0.24). Against it, under the same control, the four measures are positive (+0.08 to +0.18).
  That co-occurrence tracks recall is a known result (Kang and Choi; §7).
- **Exploratory: disagreement is slightly higher on the facts the model answers.** Against
  "accepted answer in the continuation", with the subject-token control: `U_epi/U_tot` +0.10,
  `D_h` +0.14, `D_z` +0.14. With lens entropy and the model's output entropy held fixed as
  well: +0.06, +0.08, +0.08. Only 105 prompts are answered, so this is a lead and not a result.

This is a failure to find support on a model that answers few of the facts. It is not a
refutation.

### 3.4 Stating the answer in the prompt: disagreement responds to prompt structure

We registered the operational prediction that supplying the answer lowers disagreement. It is
one proposed test of the epistemic reading, not a consequence of it.

**First run (the same 1,525 facts, registered).** In the "told" prompt the fact is stated and
then asked: "The capital of Plaza is Guarenas. The capital of Plaza is". In the control,
another fact of the same relation is stated first. The model uses the statement: its
continuation contains an accepted answer for 96.0% of the facts when told and for 9.1% in the
control.

Partial rank correlation with being told, lens entropy held fixed, at the last token of the
prompt:

| Layer | 8 | 10 | 12 | 14 | 16 | 17 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|
| `U_epi` | +0.40 | +0.67 | +0.64 | +0.07 | −0.30 | −0.54 | −0.36 | −0.30 |
| `D_h` | +0.31 | +0.78 | +0.27 | −0.35 | −0.54 | −0.62 | −0.52 | −0.48 |

Every measure is higher when told at layers 8 to 13 and lower at layers 16 to 20. The rule
needed three of the four measures to fall over the 13 layers; two did. Verdict by the rule:
neither.

With nothing held fixed, the matched-pairs effect on `D_h` is +0.98 at the last token at layer
10, −0.91 there at layer 17, and −0.98 at layer 17 at the last token of the subject in the
question. Those three became the endpoints of the second run.

**Second run (454 facts no experiment had used, registered).** Five prompts per fact, all with
the same number of tokens: an opening sentence, then the question. Nothing is held fixed. The
control opens with another fact of the same relation ("The capital of Czechoslovakia is
Prague."). In the first four rows each cell is the matched-pairs rank-biserial r of `D_h`
against the control, which is the registered statistic. The median ratio to the control is in
brackets; it is descriptive and not part of the rule. The last row compares the true statement
with the false one directly.

| Opening sentence | Example, for the fact (Rabun County, Clayton) | Last token, layer 10 | Last token, layer 17 | Subject token, layer 17 |
|---|---|---|---|---|
| True statement about the subject | The capital of Rabun County is Clayton. | +0.99 (1.22) | −0.95 (0.81) | −0.98 (0.77) |
| False statement about the subject | The capital of Rabun County is Prague. | +0.99 (1.20) | −1.00 (0.81) | −0.99 (0.76) |
| The subject in another role | The capital of Nepal is Rabun County. | +0.26 (1.02) | −0.95 (0.79) | −0.99 (0.78) |
| The true answer, attached to another subject | The capital of Czechoslovakia is Clayton. | +0.06 (1.00) | −0.11 (0.99) | +0.01 (1.00) |
| True statement against false statement | | +0.22 | +0.15 | +0.14 |

- **The first run replicates** at all three endpoints.
- **A false statement reproduces the pattern.** The model then puts the false answer's first
  token on top for 93.4% of the facts.
- **Truth is not irrelevant by the rule.** The true statement gives slightly higher `D_h` than
  the false one at all three endpoints (last row), which the rule labels "truth matters".
- **The subject in another role reproduces the fall at layer 17 and not the rise at layer 10.**
  It does not improve the measured retrieval: the true answer's first token is the model's top
  token for 3.3% of the facts, against 5.5% in the control.
- **The median changes are about 20%.** An r near ±1 means that almost all of the rank-weighted
  differences have one sign, not that the change is large.
- **Part of the fall is the denominator of `D_h`.** At the subject token at layer 17 the raw
  spread falls 5% at the median and the norm of the estimate rises 21%. See §4.2.

What this establishes is limited:

- **The control is itself a distractor.** Under it the model's top token is the control
  answer's first token for 45.4% of the facts.
- **"False" means another fact's answer.**
- **The third prompt differs from the first two in more than one way:** the subject's
  syntactic role, its distance from the question and the plausibility of the sentence. Equal
  token counts do not control for these.
- **Only one random pairing of facts was drawn.**
- **Falsity alone does not rule out every epistemic reading.** Accepting a false statement
  could still lower the model's own uncertainty.

The third prompt challenges the simple reading "disagreement tracks whether the model has the
answer" without identifying what it tracks instead. The plain result: several contrasts change
`D_h` by about 20% at the median with nearly uniform sign, and one of them does so without
improving the measured retrieval rate.

### 3.5 What disagreement does predict: the lens's own error

- **Registered, on the 49,152 positions.** With lens entropy held fixed, disagreement predicts
  the lens's reading error KL(model ‖ lens) at all 13 layers: `U_epi` +0.20 to +0.30,
  `U_epi/U_tot` +0.18 to +0.26, `D_h` +0.25 to +0.32, `D_z` +0.23 to +0.30.
- **Exploratory: it is not only how unusual the state is.** Leverage is the regularised
  quadratic score `x̃ᵀ(X̃ᵀX̃ + Λ)⁻¹x̃` of the state `x̃ = [h_l, 1]` under the lens's fitting
  statistics, where `Λ` is the lens's ridge penalty (none on the intercept). It measures how
  far the state lies from the fitting data. With leverage and the
  frequency of the current token held fixed as well, every measure still passes at all 13
  layers on natural text (medians +0.17 to +0.30). On the fact prompts it holds at the subject
  token (+0.24 to +0.39, 13 layers) and more weakly at the last token (+0.14 to +0.20, 10 to 12
  layers).
- **Exploratory: a limit.** Among the prompts that state the answer (§3.4, first run), with
  lens entropy held fixed, `D_h` does not track KL at layers 14 to 17 (−0.07 to −0.14, against
  +0.28 to +0.41 among the bare prompts).

This is a statement about the lens. The project had named it in advance as the weaker claim to
fall back on: "a depth-resolved measure of residual-stream readability".

### 3.6 As an error flag, one translator's norm captures most of the gain

**The test.** At layer `l`, using only quantities available at that layer, score every
position for risk and discard the riskiest share `q`. Let `R(q)` be the mean KL(model ‖ lens)
over the positions kept, so `R(0)` is the mean over all positions. A flag is reported by
`R(0.2)/R(0)`, the share of the mean error left. The gain of a fuller flag over a baseline flag
is `G = 1 − R_full(0.2)/R_base(0.2)`. It is a relative reduction, not percentage points of the
total.

- **Scores** come from least squares on rank-transformed features with cubic terms and
  pairwise products. In tests 1, 3 and 4 the model is cross-fitted in five folds by document,
  with the transforms fitted on the training folds. In tests 2 and 5 it is fitted on earlier
  positions and applied unchanged.
- **Baseline features:** the entropy and top probability of the reading; from test 3 on, also
  the margin between its two most probable tokens; leverage; and token rarity, the log count of
  the current token in the lens's fitting documents.
- **Strong criterion for a layer:** `G` of at least 5% with the interval above zero. From test
  2 on, the fuller flag must also leave at most 95% of the error, with that interval below
  100%. The weak criterion uses 2% and 98%.
- **Labels** need 7 of the 13 layers. "Useful" and "confirmed" mean the strong criterion. For
  what the ensemble adds beyond the norm, the first that applies: the strong criterion ("adds
  beyond the norm"), the weak one ("adds a little"), or an interval for the gain whose upper
  end is below 5% ("adds nothing material").

| Test | Positions | Baseline | Added | Gain, layers 8–20 | Layers meeting the strong criterion, of 13 | Status |
|---|---|---|---|---|---|---|
| 1 | The 49,152 on which §3.5 was found | The ensemble's entropy and top probability, leverage, token rarity | The four measures | 5.9% to 8.2% | 13 | Registered: "useful" |
| 2 | 21,216 fresh; the flag of test 1 frozen | As test 1 | The four measures | 5.8% to 8.0% | 13 | Registered: "confirmed" |
| 3 | The same 21,216 | The single translator's entropy, top probability and margin, leverage, token rarity | The four measures | 5.6% to 8.3% | 13 | Registered: "useful" |
| 4a | The same 21,216 | As test 3 | The norm of the single translator's estimate | 4.7% to 8.4% | 12 | Exploratory |
| 4b | The same 21,216 | As test 3, plus the norm | The four measures | 0.3% to 1.6% | 0 | Exploratory |
| 5a | 21,216 from documents nothing had read; risk models frozen | As test 3 | The norm | 4.3% to 8.0% | 11 | Registered: "confirmed" |
| 5b | As 5a | As test 3, plus the norm | The four measures | 1.0% to 2.7% | 0 | Registered: "adds nothing material" |
| 5c | As 5a | As test 3 | The four measures | 5.8% to 8.2% | 13 | Registered: "useful" |

In rows 4a and 4b the criterion is applied descriptively; those counts are not registered
passes or failures.

- **Three registered passes came before the finding.** In each, the baseline left out the norm
  of the estimate, which a single translator produces at no extra cost.
- **Test 1 is not an independent confirmation.** Its positions are the ones on which the
  association of §3.5 had been found.
- **Which reading is scored.** In tests 1 and 2 the lens reading is the ensemble's mean; from
  test 3 on it is the single translator's. On the fresh positions their mean KL differs by
  less than 1% at every layer and they rank positions by KL almost identically (rank
  correlation 0.999 to 1.000). That does not make the two distributions the same.
- **Why the norm.** `D_h` is exactly the raw spread divided by the norm of the ensemble's mean
  estimate, and that norm has a rank correlation of 1.00 with the single translator's. With
  the baseline held fixed, `D_h` has a partial rank correlation of −0.73 to −0.78 with the
  norm, and the three measures decoded through the unembedding −0.51 to −0.68.
- **The raw spread alone adds little:** −0.7% to 1.3% over the baseline. At layers 19 and 20
  its interval is above zero (0.9% and 1.3%).
- **What the ensemble keeps is small and probably not zero.** In test 5b its interval is above
  zero at 9 of 13 layers and below 5% at all 13.
- **The norm works inside the fitted model, not alone.** Rejecting the positions with the
  lowest norms leaves 0.90 to 0.96 of the KL, against 0.74 to 0.89 for the baseline with the
  norm.
- **Other rejection shares, test 5.** At 10% the norm gains 2.4% to 7.0% and the ensemble
  beyond it 0.1% to 1.4%. At 30%: 5.2% to 9.5% and 1.5% to 4.0%.
- **Folds separate documents, not windows.** Of the 884 fresh windows, 242 hold positions from
  more than one fold. With such windows removed from training, test 4b gives 0.5% and 0.8% at
  layers 8 and 19. The cross-fitted comparisons below remove them by design.

**A second lens (registered).** At layers 8, 14 and 19, an ensemble of 16 was trained on the
tuned lens's objective, KL(model ‖ lens), with the same text and the same bootstrap draws as
the ridge ensemble. Gains at 20% rejection, cross-fitted on the untouched positions. Here the
baseline receives two norms: the raw norm of the estimate, and its norm after the mean over
coordinates is removed. The two have a rank correlation of 1.000.

| | Ridge, layers 8 / 14 / 19 | KL-trained, layers 8 / 14 / 19 |
|---|---|---|
| The raw and centred norms | 6.5% / 5.5% / 7.3% | 3.1% / 5.4% / 9.8% |
| The ensemble beyond both norms | 0.9% / 2.3% / 2.4% | 4.9% / 1.9% / 1.4% |
| Label for the ensemble | "adds a little" | "adds nothing material" |

Labels here need 2 of the 3 layers, in the same order of precedence. The ridge lens meets both
the weak criterion and the 5% condition at 2 layers; the order gives it "adds a little".

- **Layer 8 of the KL-trained lens is an exception to its label.** The ensemble adds 4.9%
  there (interval 2.6% to 7.6%). The norms add least there (3.1%; the raw norm alone 2.6%).
- **This is not the published tuned lens.** It had one pass over 0.5 million positions with
  Adam and no weight decay. It still reads the model better than the ridge lens at all three
  layers (mean KL 2.564, 1.361, 0.635 against 3.910, 2.110, 0.774).
- **The two lenses differ in more than the objective:** sampled positions against all
  positions, no explicit regularisation, a single pass.

**Exploratory: for the ridge lens, a second translator leaves the ensemble little to add.** At
these three layers, the entropy, top probability, margin and norm of one KL-trained translator
gain 7.0%, 11.2% and 7.1% beyond the norm baseline, and ridge-ensemble disagreement then adds
−0.1%, 0.5% and 0.7%. In the reverse comparison the ridge translator's numbers add 1.3%, 0.9%
and 0.1% for the KL-trained lens, and a positive increment of its own ensemble remains at
layer 8 (3.7%, interval 0.7% to 7.5%). The size of that increment is unresolved.

### 3.7 Higher model entropy accounts for much of the KL gain (exploratory)

At one position, KL(model ‖ lens) equals the cross-entropy of the lens against the model's
whole output distribution minus the model's output entropy. This cross-entropy is not the loss
on the observed token. The mean KL among the kept positions can therefore fall for two
reasons: the lens's cross-entropy is lower there, or the model is less certain there. The
second lowers KL without lowering cross-entropy.

**Ridge lens, test 5.** Share of each KL gain that comes from lower cross-entropy:

| Layers | 8–11 | 12–16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|
| The norm (5a) | 0.06 to 0.27 | 0.62 to 0.77 | 0.47 | −0.12 | −1.24 | −1.63 |
| The ensemble beyond the norm (5b) | 1.47 to 1.65 | 1.51 to 1.99 | 1.52 | 1.73 | 0.81 | 1.77 |

A share above 1 means that the model's entropy among the kept positions fell slightly. A
negative share means that the cross-entropy left got worse.

- **The norm lowers the cross-entropy left mainly at layers 12 to 16** (by 1.3% to 2.3%). At
  layers 8 to 11 it lowers it by 0.2% to 0.8%, with every interval including zero. At layers
  19 and 20 it makes it worse (−1.9% and −2.5%, both intervals below zero).
- **The ensemble's small gain beyond the norm is mostly cross-entropy:** 1.1% to 1.7% at
  layers 8 to 18, with the interval above zero at 7 of those 11 layers.
- **KL-trained lens: all nine point estimates of the change in the cross-entropy left are
  adverse** (−0.4% to −2.7%). Not every interval excludes zero. At layer 8 the mean model
  entropy of the kept positions rises from 2.13 nats under the baseline to 2.24 with the norms
  added and 2.42 with the ensemble added as well.
- **The layer-8 exception shrinks against an oracle.** With the model's output entropy given
  to both flags, the ensemble's gain there is 0.4% (interval −0.9% to 1.8%). That is little
  incremental gain beyond a quantity the original flag does not have, so the flag's KL result
  stands as an operational result.

**With cross-entropy as the error to be flagged.** Gains at 20% rejection:

| | Ridge 8 / 14 / 19 | KL-trained 8 / 14 / 19 |
|---|---|---|
| The raw and centred norms | 0.9% / 0.5% / 0.2% | −0.1% / 0.0% / 0.1% |
| The ensemble beyond both norms | 1.2% / 1.2% / 0.3% | 0.0% / 0.2% / 0.3% |

- **Each single addition has a point estimate below 2%.**
- **Small positive effects remain for the ridge lens.** At layer 8 the ensemble's increment
  has its interval above zero (0.4% to 2.0%), and norms and ensemble together reach 2.1% (1.2%
  to 3.0%).
- **For the KL-trained lens every interval includes zero.**
- **The dependence on the error measure was visible earlier.** With cross-entropy as the error
  the gain was 0.2% to 1.9% in test 1 (exploratory) and 0.0% to 1.7% in test 2 (a secondary
  target).

Two cautions. First, this is an arithmetic split of a real KL gain. The flags are not given
the model's output entropy, except in the oracle comparison marked as such, and the split does
not show that they estimate it. Second, cross-entropy is not an entropy-free standard of
reading error either: it contains the model's entropy with the opposite sign. The split
diagnoses where a KL gain comes from. It does not make KL the wrong objective.

### 3.8 A second model: `pythia-1.4b` with few-shot prompts (registered)

The tests of §3.3 were weak because `pythia-410m` answers few of the facts. The re-test on
`pythia-1.4b` (same tokenizer and corpus, 24 layers, width 2048) was registered in four scripts
before the model was downloaded, with a gate on the model alone. On bare prompts the gate
failed: 10.1% of 1,979 facts answered (15% required). A new gate with four demonstrations per
relation in the same template, registered and then amended before its full run (§8), passed:
16.2% answered, eight relations with at least 10 answered and 10 unanswered facts. Of the 321
answered facts, 78 give the object of one of the demonstrations; in `sport`, `color` and
`occupation` the share is below that of always answering the relation's most common object.
What the gate establishes is that this fixed protocol meets the registered thresholds, not
that the model knows 16% of the facts.

A 16-member ridge ensemble was fitted at layers 8, 12, 16 and 20 on the fitting text of the
410m lens, with identical bootstrap counts; its all-data translator is below the logit lens in
KL at all four layers (3.44 against 4.59 nats at layer 8, 0.53 against 1.40 at layer 20).

**Registered result.** On the 949 facts of the eight relations (282 answered), at the last
prompt token, partial rank correlations of each measure with being answered, given subject
length (K1), the model's output entropy and top probability, `U_ale`, leverage and the
estimate norm:

| Layer | `U_epi` | `U_epi/U_tot` | `D_h` | `D_z` | raw spread |
|---|---|---|---|---|---|
| 8 | +0.03 | +0.06 | +0.05 | +0.07 | −0.01 |
| 12 | +0.03 | −0.02 | +0.00 | +0.02 | +0.05 |
| 16 | **−0.13** | −0.04 | **+0.09** | +0.06 | **+0.07** |
| 20 | **−0.08** | −0.04 | +0.03 | +0.01 | +0.04 |

Bold: 95% interval excludes zero. The rule asked for |ρ| ≥ 0.10 with the interval excluding
zero at three of four layers; no measure meets it, and the verdict is NOTHING. Three registered
sensitivity runs give the same verdict: without the 78 copied answers; without the 249 facts
whose accepted answer overlaps a demonstration object, whatever the model said; and leaving out
each relation in turn. The registered reading calls the verdict robust to these exclusions; it
is not evidence of equivalence, and it covers this model, these facts and this one set of
demonstrations.

**The positive association is there before the model-output controls.** With subject length
and `U_ale` only (a registered secondary, without a verdict), four of the five measures are
"higher on answered facts" at all four layers (`D_h` +0.16 to +0.29) and `U_epi` weakly so.
Adding the model's output entropy alone (exploratory, Codex's recomputation) brings `D_h` to
+0.06 to +0.08. The association is largely shared with the model's confidence at its output;
that is statistical redundancy, not a causal explanation. No registered criterion for a
disagreement signal beyond the baselines survives.

**Frequency, on the 1,525 facts of §3.3** (secondary): with subject length controlled, `U_epi`
rises with subject frequency (+0.15 to +0.33) and `U_ale` falls; uncontrolled, `U_epi` shows
nothing. The controlled sign agrees with 410m (§3.3); the uncontrolled pass of 410m does not
reproduce under the few-shot prompts. A partial replication under a changed elicitation.

**The subject position** (secondary, corrected). Review found that the first run at the subject
position took the final position's model entropy and top probability as covariates, not the
registered ones. Rerun on 2026-11-16 with the subject position's own (`experiments/a4f_s3_fix.py`,
registered before the run), every measure is still labelled "nothing": none meets the
three-of-four-layer criterion. Eight of the twenty pointwise intervals exclude zero, in both
directions (for example `D_z` −0.09 and −0.14 at layers 12 and 20, raw spread +0.14 at layer
16), unadjusted for multiple comparisons. The primary result was never affected.

---

## 4. Method notes

### 4.1 Check an entity-frequency result for sensitivity to subject length

The pattern "disagreement falls with entity frequency and lens entropy does not" appeared here
with no controls (`U_epi` −0.14, `U_ale` −0.02) and reversed under the registered subject-token
control set (+0.08, −0.21).

- **Exploratory: the number of subject tokens does it alone.** Held fixed without the token
  frequencies, it gives `U_ale` −0.20 and the disagreement measures +0.07 to +0.18. The token
  frequencies alone leave the measures roughly where they were without controls (−0.09 to
  +0.04).
- **Rare subjects are longer here** (rank correlation of frequency with the number of subject
  tokens −0.63). The data show sensitivity to the adjustment. No intervention shows that
  length is the cause, and why length should matter is open.
- **Subject frequency was a poor proxy for knowledge** on this model (+0.04 with the
  log-probability of the answer). Co-occurrence of subject and object was better (+0.19), as
  Kang and Choi found for other models trained on the Pile.
- **Co-occurrence counts need care.** According to the notes in the fact-sampling script, the
  infini-gram API's default settings returned zero for pairs that do co-occur; the requests
  were not kept. At its widest settings 395 of the 1,525 pair counts (26%) were still
  estimates, concentrated in a few relations.

The sign reversal is specific to this dataset and tokenizer. The check is general: a study
that grounds a lens- or probe-based measure in entity frequency should report the result with
subject length in tokens held fixed or matched.

### 4.2 Test the numerator and the denominator of a normalised spread separately

`D_h` is a spread divided by a norm. It passed three registered tests as an error flag. Adding
the norm alone to the fitted baseline then captured most of that gain, and the raw spread
alone added little (§3.6).

- **The prompt effect is partly the denominator too.** In the second run of §3.4, decompose
  the mean paired log ratio of `D_h`, statement against control, into spread and norm. The
  norm's share is 80% at the subject token at layer 17 and 49% at the last token at layer 17.
  The rise at layer 10 is 95% raw spread. The decomposition is the reviewing model's,
  reproduced here.
- **The measures decoded through the unembedding are associated with the norm as well**
  (partial rank correlations −0.51 to −0.68). That does not show a common mechanism.
- **Registration did not protect against this.** The rules fixed the test and the baseline,
  and the fault was in the baseline.

For any relative disagreement, report the numerator, the denominator and the ratio. Give the
baseline the denominator when it is available at the same layer at no extra cost. A
denominator that needs a later layer would be an oracle control only.

### 4.3 Split a KL gain, and hold the model's output entropy fixed

The model's output entropy is associated with every lens signal used here (§3.2), and it
enters both targets.

**KL as the error.** A flag can lower the KL left by keeping positions where the model is
unsure, without the lens being closer in cross-entropy (§3.7).

- **How much it mattered here.** Higher model entropy among the kept positions accounts for
  most of the norm's gain at layers 8 to 11 and 17 to 20 of the ridge lens. In all nine
  KL-trained comparisons the cross-entropy left is worse in point estimate, so it accounts
  arithmetically for the whole observed KL reduction and more.
- **Report three numbers for the kept set:** KL, cross-entropy, and the mean model entropy.
- **Repeat the test with cross-entropy as the error,** remembering that cross-entropy is not
  entropy-free either.
- **The same applies to comparisons between prompts.** In the first run of §3.4, KL(model ‖
  lens) was higher when the model was told the answer through layer 17, while cross-entropy
  was lower from layer 9. Being told halves the model's output entropy.

**The model's loss as the target.** With lens entropy held fixed, the four measures had rank
correlations of −0.25 to −0.46 with the model's loss. With the model's own output entropy held
fixed as well, at most 0.012 in absolute value. So an association with the loss says little
about an internal signal until the model's own output entropy is held fixed.

This is a finding on this text, not a general law. Mean loss and mean output entropy are close
on these positions (2.280 and 2.291 nats), which is an aggregate check and does not establish
calibration. Even a calibrated model can have a variable that predicts its loss beyond its
output entropy.

### 4.4 Give a gain over a baseline an absolute condition

A rule of the form "the fuller flag beats the baseline by 5%" can be met when both are
useless. When the flag of test 1 was applied unchanged to prompts that state the answer, it
earned the label "transfers weakly" at the last token while leaving 0.93 to 1.04 of the error
through layer 17. The baseline there left 1.01 to 1.07, worse than no flag. Later rules also
require the fuller flag to leave at most 95% of the error, with the interval below 100%. The
condition matters whenever the claim is practical usefulness over rejecting nothing.

---

## 5. What this does not show

- **One small model.** An eight-token greedy continuation contains an accepted answer for 6.9%
  of the fact prompts. That is one protocol, not a census of what the model represents, but it
  left the frequency test little to follow. The epistemic reading is unsupported here, not
  refuted in general.
- **One lens family and part of a second.** Ridge regression onto the final state at 13
  layers; a KL-trained ensemble at three layers, with a recipe that is not the published one.
- **A bootstrap is not a posterior.** The variability of 16 fits over 32 resampled chunks is
  not a calibrated Bayesian posterior, even over the lens. Variational, Laplace and
  trajectory-based posteriors over the translator were not built.
- **Optimisation is not separated from data for the KL-trained ensemble.** Its members share
  one batch order and one pass. Whether their disagreement reflects sensitivity to the data or
  the path of the optimisation is unresolved.
- **Natural text means the lens's own distribution.** Held-out documents of the corpus it was
  fitted on. A designed mix of prompts was not run beyond a 36-prompt panel.
- **The prompt experiments are confounded** in the ways listed at the end of §3.4.
- **The flag results are specific.** KL(model ‖ lens) as the error, 20% rejection as the
  primary share, one form of risk model. Failing a 5% rule is not a gain of zero.
- **Thirteen layers are not thirteen confirmations.** The intervals are pointwise and condition
  on the fitted scores, and neighbouring layers share most of their signal.
- **No mechanism.** For the ridge lens a larger estimate has a smaller relative error
  `‖ĥ − h_24‖/‖h_24‖` (rank correlation of the norm with it −0.63, −0.72, −0.68 at layers 8,
  14, 19), and the norm still adds 4.1% and 5.9% at layers 8 and 14 when the true final norm
  is known. The KL-trained translator is not trained to reconstruct the final state and does
  not reproduce its Euclidean geometry here, and its norm is informative too. No intervention
  was made.
- **Three statements rest on notes, not on kept output:** the size of the excluded positions'
  norms, the false zeros of the count API's default settings, and the lens-form side test of
  §2.
- **Novelty is unchecked.** See §7.

---

## 6. Open questions

1. **A fair test of the epistemic reading.** It needs a model that answers a useful share of
   the facts, with answered and unanswered facts matched on subject length. On `pythia-1.4b`
   with few-shot prompts (§3.8) no measure met the registered criterion. What remains open is a
   protocol where knowing a fact is less entangled with the demonstrations and with answer
   priors, and a model that answers far more than 16% of the facts.
2. **What the norm and the disagreement say about the model.** Both carry information at layer
   `l` about how certain the model will be at its output, beyond the lens's own entropy.
   Tested on 2026-11-16 as a frozen flag of `pythia-410m`'s own top-1 error on the 21,216
   untouched positions (`experiments/a1_model_flag.py`, registered before the run; design of
   test 5). At 20% rejection neither addition to the baseline of test 3 meets the registered
   seven-of-thirteen-layer rule for incremental gain. The norm gains 0.5% to 1.9%; the
   ensemble beyond it at most about 1%; without the norm the ensemble passes the weak level
   only at layer 8 (2.9%). The flags themselves do reduce the error (the baseline leaves 0.83
   to 0.90 of it); what fails is the increment. Fitted to the model's entropy instead, the
   norm does improve the prediction (Spearman 0.43 to 0.53 at layer 8, 0.84 to 0.89 at layer
   20), so the information exists but gives little extra as an error flag under this design.
   At 30% rejection the norm passes weakly at 7 layers (secondary): the result depends on
   coverage. One model, one ridge lens, Pile text; no comparison with an error predictor
   trained on the hidden states, which are not stored.
3. **Layer 8 of the KL-trained lens.** The control that would separate data from optimisation
   (bootstrap weights crossed with batch order, a longer budget) was dropped as a matter of
   cost. The saved weights cannot tell.
4. **Why a longer subject goes with higher disagreement at the last token.**
5. **Why a preceding sentence about another subject raises it.** Against the bare prompt, with
   lens entropy held fixed, the four measures have medians across layers of +0.52 to +0.65.

---

## 7. Prior work, and how far each paper was read

No paper is cited here as prior art on the strength of a summary. Each paper was fetched and
read in its extracted text on 2026-11-14 or 2026-11-15, and every quotation was checked against that text.
The table says how much of each was read; figures were not inspected. Versions and file hashes
are in [`01-related-work-and-novelty.md`](01-related-work-and-novelty.md) §8 and §9.

**The nearest published result is a negative one of the same kind.** Kim, Yoo and Oh read the
probability of the final answer along the layers with one tuned lens per model, on five models
and eleven multiple-choice datasets, taking wrong answers as the uncertain ones: "our results
show aligned trajectories for certain and uncertain predictions that both observe abrupt
increases in confidence at similar layers." They use a single translator and answer
correctness. This note adds an ensemble of translators, tests that do not rest on correctness,
and the lens's own error as a target.

| Paper | What matters here | Read |
|---|---|---|
| Belrose et al., *Eliciting Latent Predictions from Transformers with the Tuned Lens* (arXiv 2303.08112, v6) | Translators trained to minimise KL to the final layer. Its original recipe: SGD with Nesterov momentum, rate 1.0 decaying over 250 steps, clipping at norm 1, 2^18 tokens per step, weight decay 10^-3. v6 says the lenses trained that way were "severely undertrained" and recommends Muon instead. No ensemble of translators and no uncertainty over the translator anywhere in the text | Main text by quotation, checked against the text; appendices A–E directly |
| Kim, Yoo and Oh, *On the Effect of Uncertainty on Layer-wise Inference Dynamics* (arXiv 2507.06722, v2; ICML 2025) | Above. The layer at which the answer settles correlates with being wrong only weakly ("80% below 0.300", "97% positive"). No ensemble, no posterior, no measure of the lens's error | In full |
| Stolfo et al., *Confidence Regulation Neurons in Language Models* (arXiv 2406.16254, v2) | Entropy neurons change the norm of the residual stream with little direct effect on the logits and act through the scale of the final LayerNorm, so a link between norm, final LayerNorm and confidence is published. It is confined to the last layer: "Our study focuses exclusively on two particular types of final-layer components". On Pythia the effect through the LayerNorm scale is the weaker of those reported ("around 40%", against 80% in GPT-2). No lens is used | Main text and appendices A–E; F–I by heading only |
| Dakhmouche, Letellier and Gorji, *Can Linear Probes Measure LLM Uncertainty?* (arXiv 2510.04108) | Introduces a "Bayesian Linear Lens": Bayesian ridge models from activations to activations, fitted separately on correct and incorrect answers and used as features for a supervised detector. It does not decode to the vocabulary and computes no decomposition. It reports only small improvements over a raw hidden-state baseline | In full |
| Kang and Choi, *Impact of Co-occurrence on Factual Knowledge of Large Language Models* (arXiv 2310.08256) | "LLMs struggle to recall facts whose subject and object rarely co-occur in the pre-training dataset", with counts from the Pile. The remark in §3.3 and §4.1 that co-occurrence is the better proxy for knowledge is therefore not new. It filters out entities of more than three tokens, but does not report controlling the association with frequency for subject length | Abstract, introduction and its counting method |
| Young, *Epistemic Uncertainty Is Not the Reducible Kind* (arXiv 2606.12646) | A theory paper on independently trained networks. Listed contribution: "Ensemble disagreement tracks optimization, not the epistemic term". Its experiments show the mechanism: "the dispersion is controlled by the training procedure rather than by EU", and the ensemble "misestimates the epistemic term by the factor (α/τ)², unbounded in both directions and controlled by an optimization hyperparameter". Background for the limit in §5 that a bootstrap is not a posterior. It treats seed and initialisation ensembles only, with no bootstrap, no lens and no language model | Abstract to discussion, appendix C |
| Cohen, Fahn and de Melo, *Pretrained LLMs Learn Multiple Types of Uncertainty* (arXiv 2505.21218) | A supervised probe: "we fit a logistic-regression probe on the hidden states" to predict whether the answer is correct, one direction per layer and dataset; directions for different datasets are "frequently near-zero" in cosine similarity, and "correctness is treated as a proxy for uncertainty". No lens, no ensemble, no control for frequency or length | Abstract to limitations (appendix A) |
| Gu, Qiao and Luo, *Detecting the Semantic Fixed Point: A Geometric Framework for Efficient Inference* (ICML 2026) | Early exit when the hidden state stops changing, from the size of the layer's update divided by the norm of the state, and the stability of its direction. A normalised quantity with a norm as denominator, used for another purpose. Its ablation removes the normalisation ("Removing normalization degrades retention to 80.8%") but never tests the norm of the state alone, which it treats as a nuisance scale; it is a neighbour of §4.2, not a test of it. Its exit decoder is the model's own final norm and head, a logit-lens readout; no learned translator and no ensemble | Abstract to §5, appendix D.5; most tables garbled in extraction |
| He et al., *Supposedly Equivalent Facts That Aren't?* (arXiv 2503.22362, v2; COLM 2025) | Recognition of a fact depends on the frequency of subject and object: "facts with a high-frequency subject and a low frequency object are better recognised than their inverse". It matches on frequency bins and relation symmetry, and does not control or mention subject length in tokens. Background for §4.1 | Abstract to conclusion |
| Jinno et al., *Cosine Similarity as Logits?* (EACL 2026) | On the BEAR probe: "The reliance on joint probability may introduce a token length bias, favoring candidates with shorter names". A length confound in fact probing, for the object's name under candidate scoring, not for the subject's frequency. Nearest published neighbour of §4.1 | Abstract, introduction, §5.3 |
| Pettyjohn et al., *Interpreting Language Model Hidden States at Scale* (arXiv 2608.10260) | Uses "ensemble of lenses" in another sense: "a dense ensemble of 482 lenses for LLaMA-3.3-70B" is one lens per component across the model, not several translators at one place | Abstract and introduction |
| Mallen et al., *When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories* (ACL 2023, arXiv 2212.10511) | Source of the facts: the PopQA dataset, `akariasai/PopQA`, `test.tsv` | Data only; the paper was not read for this note |

Ten searches, three on 2026-11-12, three on 2026-11-14 and four on 2026-11-15, looked for a lens estimate's norm
as a predictor of that lens's error, for an ensemble of tuned-lens translators, and for the
subject-length confound. In the parts read, and in word searches of each full text, nothing
anticipates the estimate-norm finding, and no paper states method notes 4.1–4.4 in the form
given here; each has neighbours (§4.1: Jinno et al.; §4.2: Gu et al.'s normalisation ablation;
§4.3: Li, below, puts the model's next-token entropy in its surface baseline). Two papers from the last searches
were read only in their abstracts and by word search (Brzezinka, arXiv 2607.13568, entity
familiarity readouts with fabricated names matched on token length; Li, AACL 2026, uncertainty
geometry on prompts balanced for surface features, among them prompt token count and next-token
entropy); neither abstract describes a lens, an ensemble or a norm predictor. That is a statement about thirteen papers and ten searches, not a claim of novelty.

**Read on 2026-11-16** (details and file hashes in
[`01-related-work-and-novelty.md`](01-related-work-and-novelty.md) §10):
- **Liu et al., *LLM Microscope* (arXiv 2510.04013).** The nearest neighbour of §6 item 2. It
  predicts the model's answer correctness from first-token internals, logit-lens and tuned-lens
  features among them, "with about 75% accuracy". It finds that "Tuned Lens performs comparably
  to Logit Lens". It has no ensemble, does not predict the lens's own error, and z-scores the
  hidden states, so it uses no norm. It is the kind of trained error predictor that §6 item 2
  was not compared with.
- **Trimigno et al., LoRA-Lens (ESANN 2026, ES2026-221).** Low-rank tuned-lens translators,
  with KL used as the loss and as an aggregate fidelity metric only. No ensemble, no norm, no
  per-example error prediction.
- **Pearson (1897).** The classical source for §4.2: two indices with the same denominator are
  correlated "if the remaining organs be quite uncorrelated" (p. 493). With equal coefficients
  of variation the spurious value is 0.5. §4.2 concerns a neighbouring case, one ratio against
  an outcome its denominator predicts.
- **Geifman and El-Yaniv (2017).** The classical source for selective risk and coverage in §3.6
  and §4.4. They fix the risk and maximise the coverage; this note fixes the coverage.

Neither lens paper anticipates the estimate-norm finding. Still not read: the appendices of He
et al., most of Jinno et al., and Gu et al.'s appendix E.2.

---

## 8. Provenance

**Process.** Each experiment was run on Artem's go-ahead. From midday on 2026-11-11 the work
was split three ways: one AI model (Claude Fable) wrote each spec with its rule and did the
analysis; a second (Claude Opus) implemented and ran it, without editing the rule; a third
(`gpt-6.1-sol`, through the Codex CLI) reviewed the code and recomputed selected cells
independently. Its corrections are recorded in the log. The KL split of §3.7 was first found
by that reviewer, then reproduced and extended. The experiments of 2026-11-10 (§3.1 to §3.3)
predate the split: one model designed, ran and analysed them, and they have not had that
review.

**Review of this note.** The same reviewer read the first draft against the saved outputs on
2026-11-13. It checked every cell of the tables in §3.3, §3.4, §3.6 and §3.7 and the numbers
of §4, and sampled the rest; it did not check §7. It found one range across layers reported as
an interval, several labels that were too broad, and a list of sentences that claimed more
than the evidence supports, including a general argument about calibration that was false.
The draft was revised in response. A bounded second pass then checked that the corrections
had been applied and checked the numbers that were new in the revision. It asked for a few
further qualifications, which are made here. It was not a second full audit. The prior-art
reads of 2026-11-14 came after both passes; §7 was reviewed separately on 2026-11-15 and
narrowed in response. §3.8 (2026-11-15) followed the same split, except that the specs and the
analysis were written by Claude Opus in the main session; its results and the wording of §3.8
were reviewed by the same reviewer, which reproduced the 20 primary estimates and the
sensitivity runs and found the defect stated there.

Scripts are in `experiments/`, outputs in `results/phaseA/`, and each log entry is in
[`00-research-log.md`](00-research-log.md).

| Section | Scripts | Outputs | Log entry |
|---|---|---|---|
| §2, lens and ensemble | `step2_ridge_lens.py`, `step3_posterior.py`, `step4_decomposition.py` | `lens_K16_m32_seed0.pt`, `lens_K16_m2_seed0.pt`, `g0.json`, `step2.log`, `step3.log`, `step4.log` | 2026-11-10 (later) |
| §3.1, §3.2, §3.5 | `s0_measure.py`, `s0_analysis.py` | `s0_measures.npz`, `s0_summary.json`, `s0.log`, `s0_analysis.log` | 2026-11-10 (third entry) |
| §3.3, §4.1 | `s1_facts.py`, `s1_measure.py`, `s1_analysis.py` | `s1_facts.json`, `s1_counts_cache.json`, `s1_measures.npz`, `s1_summary.json`, `s1.log`, `s1_analysis.log` | 2026-11-10 (fourth entry) |
| §3.4, first run | `s5a_measure.py`, `s5a_analysis.py`, `s5a_explore.py` | `s5a_measures.npz`, `s5a_summary.json`, `s5a_analysis.log`, `s5a_explore.log` | 2026-11-11 (third entry) |
| §3.4, second run | `s5b_facts.py`, `s5b_measure.py`, `s5b_analysis.py` | `s5b_facts.json`, `s5b_measures.npz`, `s5b_summary.json`, `s5b_analysis.log` | 2026-11-11 (fifth entry) |
| §3.5, leverage | `a1_leverage.py`, `s0_leverage.py`, `a1_leverage_s0.py` | `a1_leverage.log`, `s0_leverage.npz`, `a1_leverage_s0.log` | 2026-11-11 (first and second entries) |
| §3.6, test 1; §4.4 | `a1_utility.py`, `a1_utility_sensitivity.py` | `a1_utility.json`, `a1_utility.log`, `a1_utility_sensitivity.log` | 2026-11-11 (fourth entry) |
| §3.6, tests 2 to 4; §4.2 | `a1_fresh_measure.py`, `a1_fresh_analysis.py`, `a1_fresh_explore.py` | `a1_fresh_measures.npz`, `a1_fresh.json`, `a1_fresh_analysis.log`, `a1_fresh_explore.log` | 2026-11-11 (sixth entry) |
| §3.6, test 5 and the second lens | `a1_norm_train.py`, `a1_norm_measure.py`, `a1_norm_analysis.py` | `kl_lens_K16_seed0.pt`, `a1_norm_measures.npz`, `a1_norm.json`, `a1_norm_train.log`, `a1_norm_analysis.log` | 2026-11-12 |
| §3.7, §4.3, §5 | `a1_norm_explore.py`, `a1_norm_explore2.py` | `a1_norm_explore.log`, `a1_norm_explore2.log` | 2026-11-12 |
| §3.8, gates | `a4_gate.py`, `a4f_gate.py` | `a4_gate.log`, `a4_gate.json`, `a4_facts_model.npz`, `a4f_gate.log`, `a4f_gate.json`, `a4f_facts_model.npz` | 2026-11-15, both entries |
| §3.8, lens and result | `a4_fit.py`, `a4_measure.py`, `a4_analysis.py`, `a4f_s7_copy.py`, `a4f_s8_robust.py` | `lens14b_K16_seed0.pt`, `lens14b_lev.pt`, `a4_fit.log`, `a4f_measures.npz`, `a4f_measure.log`, `a4f.json`, `a4f_analysis.log`, `a4f_s7_copy.log`, `a4f_s8_robust.log` | 2026-11-15 (latest) |

The reviews are in `results/phaseA/review_codex_2026-11-11.txt`,
`results/phaseA/review_codex_2026-11-12.txt`, `results/phaseA/review_codex_2026-11-13.txt` and
`results/phaseA/review_codex_2026-11-15.txt`.
The project was not a git repository while the experiments ran, so there is no commit hash
for any run; the docstring hashes in the logs are the only record of which rule text was in
force. Everything was committed afterwards, on 2026-11-16.

**Figures and references (added 2026-11-17).** `experiments/paper_figures.py` draws
`fig_flag_gains` (§3.6 test 5, §3.7, §6 item 2) and `fig_14b_answered` (§3.8) from the saved
outputs above, and asserts the plotted ranges against the tables of this note. Panel b of
`fig_flag_gains` is read from `a1_norm_explore2.log`, the only saved form of the
cross-entropy gains; its KL column is checked against `a1_norm.json`. The earlier figures are
listed in the README. BibTeX for every source of §7 is in
[`references.bib`](references.bib).
