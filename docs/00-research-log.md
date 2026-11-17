# Research Log

Append-only record of what was investigated, how each finding was established, and what was decided.
Newest entries at the top. The point of this file is **provenance**: six months from now, "we checked
that" is worthless without a record of *how* we checked and *how reliably*.

---

## 2026-11-17 — Materials for a paper: two figures, a bibliography, the PopQA checksum

Asked by the project owner after the closing, to fill the gaps between the repository and a
paper. No experiment was run and nothing was fitted.

- **Figures.** `experiments/paper_figures.py` draws `results/phaseA/fig_flag_gains.{png,pdf}`
  (note §3.6 test 5, §3.7, §6 item 2: the gains of norm, ensemble, and ensemble beyond the
  norm for three errors) and `fig_14b_answered.{png,pdf}` (§3.8: primary and S1 partial
  correlations on `pythia-1.4b`). Sources: `a1_norm.json`, `a1_model_flag.json`,
  `a1_norm_explore2.log` (the cross-entropy column; its KL column agrees with `a1_norm.json`
  to the log's rounding at all 39 cells) and `a4f.json`. The script asserts the ranges the
  note quotes (5a 4.3–8.0%, 5b 1.0–2.7%, 5c 5.8–8.2%, M-i 0.5–1.9%, §3.8 table cells, S1 `D_h`
  +0.16 to +0.29). All passed. The figures were inspected after rendering.
- **Bibliography.** `docs/references.bib`, 22 entries: every source of note §7 plus Pythia,
  the Pile, infini-gram, PopQA and `pile-10k`. Metadata from the arXiv API, the ACL Anthology
  .bib files, doi.org (ESANN), Crossref (Pearson) and the PMLR page of Gu et al.
  (PMLR 306:37195–37228); only paper identifiers and titles were sent.
- **PopQA pinned.** The `test.tsv` used: 14,268 lines, SHA-256 `9a5227f4…356e6089b` (full hash
  in the README).
- README gained a "Materials for a paper" section; note §8 gained a paragraph on the figures
  and the bibliography, and its sentence on git was corrected (the repository was created
  after the runs, on 2026-11-16).
- Still outside the repository by decision: the lens weights, the 410m fitting statistics and
  `s0_measures.npz`.

---

## 2026-11-16 (closing) — Programme concluded

Decided by the project owner on 2026-11-16, on my recommendation.

- **The epistemic reading is closed as unsupported.** Lens disagreement as the model's epistemic
  uncertainty failed every test on `pythia-410m` (§3.2–§3.4 of the note). On `pythia-1.4b` with
  few-shot prompts the registered A4f verdict is NOTHING, robust to the registered exclusions and
  unchanged in the corrected subject-position run. This holds for the Pythia models, prompts
  and lens tested; it is not a refutation in general.
- **A2 is closed.** The positive association with answered facts is substantially attenuated by
  the model's output entropy alone (D_h from +0.16–0.29 to about +0.06). It is recorded as
  explained by the model's own confidence: redundancy, not a causal account.
- **What survives (A1, A3; `docs/11-artifacts.md`):**
  - Disagreement predicts the lens's own reading error.
  - A single translator's estimate norm carries most of that (confirmed on untouched text and
    in a second lens). Much of every KL gain is the model's entropy among the kept positions.
  - As a flag of the model's own top-1 error, neither the norm nor the ensemble adds a
    registered gain.
  - Four method notes.
- **Not run, by decision:** A4 with demonstration-stable "known" labels. On 1.4b it would have
  too few known facts to be informative; a decisive test needs a larger model than this machine
  and disk cap allow.
- **Final write-up:** `docs/12-negative-methods-note.md`, status "Final". The published page was
  updated to say the same. Whether to show the note outside remains the owner's decision.
- **Left open:** the `guard.py` memory reading; the S0 prompt mix; the NaN in `a1_utility`'s
  secondary output; archiving 4.6 GB of 410m statistics.

---

## 2026-11-16 (later) — The last four prior-art sources read

A sub-agent fetched and read arXiv 2510.04013 (*LLM Microscope*, v1), ESANN 2026 ES2026-221
(LoRA-Lens), Pearson (1897) and Geifman and El-Yaniv (2017, arXiv v2). It searched with generic
terms only and saved raw files and extracted text in the scratchpad (`priorart4/`).

Verification in this session:
- File hashes matched.
- 26 quotations were checked against the extracted text: 22 matched verbatim, and 4 differed
  only by layout (curly apostrophes, a subscript break, OCR in Pearson).
- Pearson's pp. 490 and 493 were checked against the page images, including formulas (iv)–(vi).
- The undefined "forward kl" feature labels of LLM Microscope's Figure 8 were confirmed in the
  text.

Outcome:
- Neither lens paper anticipates the estimate-norm finding. Neither has a translator ensemble
  or predicts the lens's own error.
- LLM Microscope is the nearest neighbour of note §6 item 2: a supervised correctness predictor
  on lens features and hidden states, the comparator that item lacks.
- Pearson and Geifman and El-Yaniv are now the classical references for method notes 4.2 and
  4.4.

Recorded in `docs/01` §10, note §7 and the README.

---

## 2026-11-16 (later) — Results: S3 corrected, all "nothing"; the model's-error flag gives little increment

### What was done
Opus agents implemented and ran both registered scripts (entry below), docstrings untouched
(hashes `5c7bb3647ff62c24`, `89ddc9a484e5719c` re-verified after the runs; `a4_analysis.py`
whole-file sha256 unchanged, `6195ddf0…`). No crash fixes, no deviation after real output.
Codex reviewed both (message 14, verbatim in `results/phaseA/review_codex_2026-11-16.txt`).

### S3 corrected (`a4f_s3_fix.py`; outputs `a4f_s3_fix.{log,json}`, `a4f_s3_model.npz`)
- Checks: subject positions match `pos_index[1]` for all 1,979 facts; final-position entropy vs
  the facts file 0.0; subject-position entropy vs `s_ce − s_kl` 5.7e-5 nats at every layer; the
  defective S3 reproduced to 0.0. Forward pass of 1.4b 785 s on CPU.
- Every label "nothing"; descriptive verdict NOTHING. Eight of twenty pointwise intervals
  exclude zero, both directions (U_epi −0.083 L12; U_epi/U_tot −0.072 L12, −0.079 L20; D_z
  −0.092 L12, −0.140 L20; D_h +0.101 L16; raw_spread +0.139 L16, +0.068 L20), unadjusted.
- Verified: I recomputed the corrected labels and two cells from the saved npz; Codex reproduced
  both tables exactly. Codex's narrowing adopted: the correction establishes compliance with the
  specification, not a mechanism ("now for the right reason" dropped).

### The model's own error as the flag target (`a1_model_flag.py`; outputs `a1_model_flag.{log,json}`)
- Synthetic cases 1–3 gave the intended labels before the real run (56 s).
- **M-i "not confirmed"** (norm over BASE1: G(0.20) +0.5% to +1.9%, weak 0/13);
  **M-ii "adds nothing material"** (≤ about 1%, interval below 2% at 13/13);
  **M-iii "nothing"** (weak pass only at layer 8, +2.9% [1.8%, 4.0%]).
  BASE1 leaves 0.90 (L8) to 0.83 (L20) of the error; oracle 0.72; the model's own output
  entropy (late reference, not an attainable ceiling) 0.796, of whose reduction BASE1 reaches
  0.51→0.84 and BASE1+norm 0.59→0.92 over layers 8→20. The raw norm alone is worse than random.
- Secondaries: q = 0.10 nothing passes; q = 0.30 M-i weak 7/13, M-iii weak 8/13 (coverage
  dependence, labels unchanged); model_nll target: weak 2/13 at most.
- Descriptive: fitted to the model's entropy, Spearman with it rises BASE1 → BASE1+norm from
  0.425 to 0.533 (L8) and 0.838 to 0.890 (L20).
- Verified: I reran the script; log and JSON identical. Codex reran it (identical), checked the
  frozen fit, the alignment of model_ok with the features and the late-reference share. Its
  correction adopted: my draft's "below the weak level everywhere" was wrong (M-iii layer 8);
  BASE1 is "the specified baseline" (it includes leverage and token rarity), not confidence
  alone. Harmless logging deviation: the first line carries the hash list, not the bare hash.

### Reading (Codex's narrowed wording, adopted)
- S3: "Corrected S3 leaves every measure labelled 'nothing': none meets the registered
  three-of-four-layer criterion using subject-position model quantities." A4's verdict stands.
- Open question 2: "At 20% rejection, neither addition meets the registered seven-layer
  incremental-gain rule. Separately fitted entropy predictions improve, but incremental
  error-flag gains remain small under this design." One model, one ridge lens, Pile text, no
  comparison with an error predictor trained on hidden states.

Docs updated: note §3.8 (S3 paragraph) and §6 item 2; `docs/11-artifacts.md` A1 row; README.

---

## 2026-11-16 — Registered: S3 corrected, and the model's own error as a flag target

Specs fixed at 20:35, before any code or run (results in the entry above):
- `experiments/a4f_s3_fix.py`, docstring sha256[:16] `5c7bb3647ff62c24`: the A4f S3 secondary
  rerun with the subject position's own model entropy and top probability (Codex's defect,
  message 13). Expected: every label "nothing".
- `experiments/a1_model_flag.py`, docstring sha256[:16] `89ddc9a484e5719c`: open question 2 of
  the note — frozen risk models (Part R design) with the model's top-1 error as the target, on
  the 21,216 untouched positions. Expected: M-i weak or not confirmed; M-ii adds nothing material.

---

## 2026-11-15 — A4f on `pythia-1.4b`: verdict NOTHING, robust to the registered exclusions

### What was done

Following the few-shot gate's PASS (entry below), the Opus agent ran A4's steps under the
gate's registered amendment (few-shot read prompts; the fit unchanged). Code changes were
option flags only (`--gate` in `a4_fit.py`; `--facts`, `--gate` and the subject offset inside
the query line in `a4_measure.py`); `a4_analysis.py` was not edited (whole-file sha256
`6195ddf0…` as recorded before measuring). S7 and S8/S9 call `a4_analysis.main()` unchanged on
fact-filtered copies. All six docstring hashes unchanged.

| Step | Wall time | Peak RSS | Key check |
|---|---|---|---|
| Fit, K=16, layers 8/12/16/20 | 2 h 32 min | 18.4 GiB | windows identical to 410m's; bootstrap counts identical; sinks 0.46% |
| Fit check (registered) | — | — | all-data translator below logit lens: 3.44 vs 4.59, 2.21 vs 2.88, 1.03 vs 1.91, 0.53 vs 1.40 nats → PASS |
| Measurement | 18 min | 10.8 GiB | decoder vs head 1.8e-5; entropy vs facts file 0; D_h identity exact |
| Analysis, S7, S8/S9 | seconds | — | — |

Lens files: `lens14b_K16_seed0.pt` (1.06 GiB), `lens14b_lev.pt` (64 MiB). Project 14.48 GiB of
the 15 GiB cap.

### Result (registered)

949 facts in 8 informative relations, 282 answered; final position; covariates P (K1, model
entropy, model top probability, U_ale, leverage, s_est_norm). Partial ρ with `correct`:

| Layer | U_epi | U_epi/U_tot | D_h | D_z | raw_spread |
|---|---|---|---|---|---|
| 8 | +0.028 | +0.063 | +0.048 | +0.068 | −0.005 |
| 12 | +0.030 | −0.016 | +0.001 | +0.019 | +0.050 |
| 16 | −0.132* | −0.043 | +0.092* | +0.058 | +0.070* |
| 20 | −0.082* | −0.037 | +0.032 | +0.009 | +0.040 |

(* interval excludes zero.) All labels "nothing" → **VERDICT: NOTHING**. S7 (without 78 copied
answers), S8 (without 249 facts whose answers overlap a demonstration object) and S9 (each of
the 8 relations left out) all NOTHING → registered reading **"robust"**.

Secondaries (labels, no verdict): S1 (K1 + U_ale only): U_epi/U_tot, D_h, D_z, raw_spread
"higher on known" (4/4 layers; D_h +0.16 to +0.29), U_epi "weakly higher". S2 (P without
s_est_norm): D_z "weakly higher", rest nothing. S4 (substring label): nothing. S5: every
measure tracks s_kl positively and s_ce negatively. S6 (1,525 S1 facts, frequency): K0 U_epi
nothing; K1 U_epi "reversed" (+0.16 to +0.33), U_ale "tracks". Model entropy vs correct given K1:
−0.49.

### How it was checked

- Main session: hashes; diffs of fit/measure against pre-edit copies (options only);
  `a4f_analysis.log` reproduced byte-identically from the npz files.
- Codex (message 13): no verdict-changing bug; reproduced all 20 primary cells and the S7/S8
  U_epi values; S8 flags exactly 249 facts.
- **Defect (Codex):** S3, the subject-position secondary, takes the final position's model
  entropy and top probability as covariates (`a4_analysis.py`, the covariate assembly), not the
  subject position's as its docstring says. S3's control set is therefore wrong; the primary is
  unaffected. Not rerun.
- **Corrections to my first reading (Codex):** in S1 U_epi is only "weakly" higher; in S2 D_z
  is weakly higher, not nothing.

### What may be claimed (Codex's narrowing adopted)

- On `pythia-1.4b`, with this one few-shot protocol, **no disagreement measure meets the
  registered multi-layer criterion** for separating answered from unanswered facts under P. The
  verdict survives the registered exclusions; that is not evidence of equivalence, and U_epi at
  layer 16 (−0.13 [−0.20, −0.07]) and D_h at layer 16 (+0.09) are pointwise associations that
  fail the cross-layer rule.
- **A2** (disagreement higher on known facts) appears without the model-output covariates and
  is substantially attenuated by the model's output entropy alone (Codex, exploratory: D_h
  +0.16/+0.28/+0.29/+0.25 → +0.06/+0.06/+0.08/+0.06). That is statistical redundancy with the
  model's confidence, not a causal account; no registered incremental A2 criterion survives P.
- **Frequency:** the controlled positive association of U_epi with subject frequency agrees
  with 410m; the uncontrolled pass does not reproduce. A partial replication under changed
  elicitation.

### Decision

A4 is done. The epistemic reading fails its fair-test re-run in this form; A2 is not supported
as a signal beyond the model's confidence (whether to close it is a research decision,
Artem's call). Written into the note as §3.8. Remaining open: a protocol less entangled with
demonstrations and answer priors, on a model that answers far more of the facts.

---

## 2026-11-15 (later) — Few-shot gate on `pythia-1.4b` passes; the A4 lens part is running

### What was done

After the bare-prompt gate failed, Artem approved a re-test of the gate with few-shot prompts
("let's do it then"). This is a new registration, not a retry; the bare-prompt gate stays failed.

- **Spec** `experiments/a4f_gate.py`, registered 17:17:59 (sha256[:16] `850cd18218361a18`).
  Per relation, the 4 most popular PopQA rows outside the 1,979 facts and sharing no subject with
  them, with distinct objects, written in the relation's template before the fact's bare prompt;
  8-token greedy continuation cut at the first newline; same rule (a)–(c) as the bare gate. If
  PASS, A4's fit, measurement and analysis run as registered with the few-shot prompts.
- **Amendment** at 17:22:15 (`e25411af4a30b3e8`), after a smoke test on 3 `capital` facts per
  set and before the full run: `color` has only 3 distinct objects among its eligible rows (the
  assert of 4 would have crashed), example subjects repeated, and "D.C.." got a second full stop.
  Changed: minimum 3 examples, distinct subjects, no double full stop. The docstring's opening
  phrase "before any few-shot prompt was run" describes the first registration; the amendment came
  after six smoke-test outputs (Codex, message 12).
- **Run:** 74 min, peak RSS 8.9 GiB, CPU, offline. Log `results/phaseA/a4f_gate.log`, outputs
  `a4f_gate.json`, `a4f_facts_model.npz`.

### Result

| Criterion | Few-shot | Bare prompt | Needed |
|---|---|---|---|
| (a) correct share | 0.162 (321 / 1,979) | 0.101 | ≥ 0.15 |
| (b) informative relations | 8, 282 correct | 4, 169 | ≥ 5, ≥ 150 |
| (c) co-occurrence vs correct, S1 facts | +0.282 [+0.231, +0.327] | +0.160 | > 0 |

**GATE: PASS.** Informative: capital, capital of, country, author, occupation, genre, sport,
color. 187 facts are correct only with few-shot prompts, 66 only bare.

**Caveats, all descriptive.**
- 78 of the 321 correct answers are the object of one of the relation's examples (all 10 in
  `color`, 35 of 75 in `country`). Without them the share is 0.123 over all facts (0.128 over the
  1,901 kept), which would fail (a); (b) would still pass (7 relations, 207 correct).
- In `sport` (0.36 vs 0.63), `color` (0.40 vs 0.84) and `occupation` (0.12 vs 0.17) the share is
  below always answering the relation's most common object.
- The selection rule picked some poor demonstrations: Delhi → Tughlaq dynasty, Greek → Turkey,
  Muhammad → Hanif, Spain → non-denominational.

### How it was checked

Main session: hashes; share and informative relations recomputed from the npz; the copy
sensitivity above. Codex (message 12): reconstructed the examples from PopQA, checked every prompt,
the truncation and the labels, and recomputed the bootstrap (0.162203; 8 relations, 282;
+0.282281 [0.231298, 0.326974]); no bug that flips PASS; lookaround boundaries change no label;
without the newline cut, four more successes.

### What may be claimed

Codex's wording: this fixed few-shot protocol meets the registered eligibility thresholds. It does
not establish that the model knows 16.2% of the facts, nor adequate power, nor epistemic validity.

### Registered before any lens reading

- **S7** `experiments/a4f_s7_copy.py`, 18:38:59 (`1e72ad8854bb89bf`): the primary analysis without
  the 78 flagged successes.
- **S8, S9** `experiments/a4f_s8_robust.py`, 18:43:47 (`673ac28bdbda39ed`), after Codex noted
  that S7's flag depends on the output: S8 drops every fact whose accepted answers overlap a
  demonstration object, whatever the model said; S9 leaves out each informative relation in turn.
  The primary verdict is "robust" only if S7, S8 and every S9 run agree. S7's reading is narrowed,
  and the scope of any verdict is stated: this model, these facts, this one demonstration set.

At registration no lens file or measure existed (checked: no `lens14b_*` or `a4f_measures*` in
`results/phaseA`). The fit, measurement and analysis are running (Opus).

---

## 2026-11-15 — A4 on `pythia-1.4b` stopped at its gate: the model answers 10% of the facts

### What was done

Artem asked for the next experiment and approved A4 with "Do it, opus executes, codex reviews".
Four scripts were specified, each with its rule in the docstring, before the model was
downloaded: `experiments/a4_gate.py` (step 0), `a4_fit.py`, `a4_measure.py` and
`a4_analysis.py`. Docstring sha256[:16], recorded at 14:59:37: `4e7ffc49db442b59`,
`b09d3af27e14e37a`, `206a909829eb8cbc`, `72181c84548b8fd2`; all four unchanged afterwards.
An Opus sub-agent implemented them and ran the gate. The analysis passed four synthetic tests
(planted lower, planted higher, through the denominator only, no signal → the intended verdict
each time), and its whole-file hash was recorded before any measurement
(`results/phaseA/a4_analysis_file_sha_before_measure.txt`).

**Gate (registered).** On 1,979 bare prompts (the 1,525 S1 facts and the 454 S5b facts), 8-token
greedy continuation, `correct` = an accepted answer as whole words. PASS needs (a) a correct
share ≥ 0.15; (b) ≥ 5 relations with ≥ 10 correct and ≥ 10 incorrect facts, holding ≥ 150
correct; (c) on the S1 facts, a positive within-relation Spearman of co-occurrence with `correct`,
interval above zero.

`EleutherAI/pythia-1.4b` at commit `fedc38a1`, float32, CPU, 16 threads, `nice 10`; 66 min, peak
RSS 9.3 GB. Log `results/phaseA/a4_gate.log`, outputs `a4_gate.json`, `a4_facts_model.npz`. The
model (2.8 GB) is in the Hugging Face cache outside the project.

### Result

| Criterion | Value | Needed | |
|---|---|---|---|
| (a) correct share | 0.101 (200 / 1,979) | ≥ 0.15 | no |
| (b) informative relations | 4 (capital, capital of, sport, color), 169 correct | ≥ 5, ≥ 150 | no |
| (c) co-occurrence vs correct, S1 facts | ρ = +0.160 [+0.115, +0.202] | > 0, interval above 0 | yes |

**GATE: FAIL.** `a4_fit.py`, `a4_measure.py` and `a4_analysis.py` were not run; no lens was fitted
and no statistics were written. Their code exists below the docstrings and has never been executed.

Descriptive: substring share 0.105 (S1 facts 0.109, against 0.069 for `pythia-410m` under the same
substring label); 11 of 16 relations have ≤ 9 correct, five have none. Median model output
entropy 4.56 nats on correct facts, 5.64 on incorrect.

### How it was checked

- **Main session:** docstring hashes recomputed; the analysis file hash matches the recorded one;
  share and informative-relation counts recomputed from `a4_facts_model.npz`.
- **Codex** (message 10, `results/phaseA/review_codex_2026-11-15.txt`): recomputed all three
  criteria independently (200 / 1,979; four relations, 169 correct; +0.160159 [0.115269,
  0.201748]); no bug that could change the verdict; replacing `\b` with S5b's lookaround boundaries
  changes no label; first-step logits are indexed correctly (and the gate does not use them).
- **Robustness of FAIL:** under the substring label, five relations become informative, but (a)
  still fails (208 correct, 297 needed).

### What may be claimed

Codex's wording, adopted: under bare-cloze, eight-token greedy elicitation, `pythia-1.4b` gives
accepted whole-word answers for 10.1% of the 1,979 facts, with four relations meeting the
informative-relation threshold. The gate fails, and the planned bootstrap-lens replication is
not run. Descriptively, on the S1 facts, within-relation co-occurrence ranks correlate positively
with correctness (+0.160 [0.115, 0.202]); on 410m the comparable figure used the substring label.

Not claimed: that the model "lacks the knowledge" (other elicitation, longer continuations or
fuller alias lists could raise the share), or a power calculation. The gate was the registered
stop, and it stopped.

### Decision

A4 in its registered form is closed. A2 stays a lead with no deciding experiment. Re-running with
a new elicitation (few-shot prompts, a larger model) would be a new spec, not a retry of this one.

---

## 2026-11-14 — Prior-art reads for the note: nothing found pre-empts it; two of its remarks are known results

### What was done

Open question 1 of the entry of 2026-11-13 and item 2 of the README's next actions; Artem said
to continue. No model run. The note said its nearest papers had not been read in full.

- **Eight papers fetched and read in extracted text,** to the extent recorded per paper in
  [`01-related-work-and-novelty.md`](01-related-work-and-novelty.md) §8, with version, page
  count and file hash: the tuned-lens paper's appendices; *Confidence Regulation Neurons* from
  §5 on; Kim, Yoo and Oh (2507.06722) in full; Cohen, Fahn and de Melo (2505.21218), Gu, Qiao
  and Luo (ICML 2026), Young (2606.12646), Kang and Choi (2310.08256) and Pettyjohn et al.
  (2608.10260) in part.
- **Four searches.** One located Gu et al. by title. Three looked for an ensemble of tuned-lens
  translators, for a predictor of a lens's reading error from a norm, and for the
  subject-length confound in frequency studies. The last three papers above came from them.
- **Method.** PDFs from arXiv and the PMLR site, text by `pdftotext`, read here. Figures were
  not inspected. For each paper a word search of the whole text for "ensemble", "bootstrap",
  "posterior" and related terms. Every quotation written into `01` and the note was checked
  against the extracted text by exact match (18 of 18).
- **Who did what.** All of it in the main session. No sub-agent, no Codex review.
- **Changed.** `01` (tuned lens raised to `[READ]`, checklist items closed, new §8), the note
  (§7 rewritten, Kang and Choi cited in §3.3 and §4.1, status line), `11-artifacts.md`, the
  README, and the published page (Version 2 at the same link: prior-work table and two
  sentences).

### Results

- **Nothing found pre-empts the four method notes or the estimate-norm finding,** in the parts
  read and in the word searches. That is a statement about these papers and six topic
  searches, not a claim of novelty.
- **The nearest published result is a negative one of the same kind.** Kim, Yoo and Oh (ICML
  2025) read answer probabilities along the layers with one tuned lens per model, five models,
  eleven multiple-choice datasets, wrong answers as the uncertain ones: "our results show
  aligned trajectories for certain and uncertain predictions". No ensemble, no posterior, no
  lens-error target, and correctness as the proxy.
- **Two remarks in the note are known results:**
  - co-occurrence of subject and object tracks recall, on Pile-trained models (Kang and Choi,
    2023). The note presented it as an observation of S1;
  - the general link between norm, final LayerNorm and confidence (Stolfo et al.), which the
    note already cited.
- **A detail that matters for our model.** Stolfo et al. report that on Pythia the share of an
  entropy neuron's effect that goes through the LayerNorm scale is "around 40%", against 80%
  in GPT-2. Their study is "exclusively" about final-layer components.
- **"Ensemble of lenses" already has another meaning.** In Pettyjohn et al. it is one lens per
  component across a model ("a dense ensemble of 482 lenses"), not several translators at one
  place. Wording to watch if the note goes out.
- **Background for one of the note's limits.** Young lists "Ensemble disagreement tracks
  optimization, not the epistemic term" as a contribution, for independently trained networks.
  Its theorems were not read.
- **The tuned-lens paper's appendices hold nothing on our question:** further evaluation,
  qualitative examples, iterative inference, ablation details, static analysis.

### What it means for H0–H10 / gates

Nothing changes for any hypothesis or gate. The note's standing is clearer: its negative
result agrees with a published one obtained with a single lens and correctness labels, and
what it adds is the ensemble, tests that do not rest on correctness, and the two findings
about the error flag.

### Decisions taken

None.

### Open questions

1. Whether to show the note to anyone. Unchanged; Artem's call.
2. Still owed before a submission: the results sections of the three partly read papers on
   uncertainty; two items known only from snippets (a token-length bias in fact probing, and
   He et al. 2503.22362 on entity frequency and subject position); a fresh search.
3. §7 of the note and its two new citations have not been reviewed by Codex.
4. A4 on `pythia-1.4b`: a download and a decision on the disk cap. Unchanged.
5. Carried over: the guard reads the wrong memory figure; the designed-mix S0; the NaN in
   `a1_utility`'s secondary transfer output.

---

## 2026-11-13 — The negative/methods note is drafted; the review corrected one misread range and removed a false general argument

### What was done

Open question 1 of the entry of 2026-11-12; Artem said to write it. No model run and no new
experiment.

- **The note:** [`12-negative-methods-note.md`](12-negative-methods-note.md), about 7,400 words
  with tables, written for a reader who has never seen this project. Claim, setup, seven result
  sections, four method notes, limits, open questions, how far each cited paper was read, and a
  table from each section to its scripts, outputs and log entry.
- **Scope.** A1 and A3 of [`11-artifacts.md`](11-artifacts.md) together, as their "Next step"
  said, with the G1 checks, the S0 sign, S1, S5a and S5b as the negative results.
- **Checked here before the review.** Every number in the draft is present in the logs (a
  script; 286 numeric tokens), each table was compared with this log by hand, and the S5b and
  S1 tables with the raw analysis logs.
- **Who did what.** Written in the main session. Nothing was executed, so no Opus sub-agent.
  Review: Codex, eighth and ninth messages of the same conversation, saved verbatim in
  `results/phaseA/review_codex_2026-11-13.txt`. Every factual point of the review was checked
  against the scripts and saved outputs before it was applied.
- **Also changed.** `README.md` and `11-artifacts.md` point to the note. On Artem's request to
  save the results in the documentation: the gate table in [`07-risks.md`](07-risks.md) now
  records the outcomes of G0, G1 and G2; [`04-experiments.md`](04-experiments.md) opens with
  which specs were run and in what form; the stale "Next actions" in the README is rewritten.
- **Web page.** A condensed version of the note with five figures, published as a private
  artifact: https://claude.ai/artifact/URG8QVPVctYiSF688ddZEe (Version 1). Source kept in the
  session scratchpad only. It leaves out Artem's name. The by-products page of 2026-11-12
  (https://claude.ai/artifact/XDkUztycRDQxSFgLYMEDCH) is unchanged.

### Results

No new result. What the review changed in the note:

- **One number was misattributed, and the fault starts in this log.** In the fourth entry of
  2026-11-10 the G2 row reads "`U_epi` +0.08 (−0.01 to +0.17)" and "`U_ale` −0.21 (−0.26 to
  +0.07)". Those brackets are the range of the point estimate over layers 8–20, not intervals
  (`s1_summary.json`: median +0.082, layers from −0.006 to +0.165). The draft called the first
  an interval. Corrected in the note; a clarification is added to that entry.
- **A general argument was false.** The draft said the loss of a calibrated model cannot
  validate an internal uncertainty signal. Calibration on average does not imply that; Codex
  gave a two-group counterexample. What stands is the finding on this text: with the model's
  own output entropy held fixed, the association of every measure with the loss is at most
  0.012. It is now part of the note on model entropy, not a note of its own.
- **Labels were too broad in four places.** The length-only adjustment in S1 is exploratory;
  co-occurrence is secondary; the entropy control in S0 is marked in its script as outside the
  rule; the median ratios in S5b are descriptive. The "layers passing" counts for the
  exploratory norm rows are a descriptive use of the rule.
- **The title and summary claimed too much.** "Does not behave like the model's epistemic
  uncertainty" became "limits of an epistemic interpretation". "Much of every such gain is the
  model's own entropy" contradicted the ridge ensemble's remainder, which is mostly
  cross-entropy; the small positive effects are now in the summary.
- **Left out and now in.** The lead that disagreement is slightly higher on facts the model
  answers; the direct contrast of the true against the false statement in S5b (+0.22, +0.15,
  +0.14, "truth matters"); that the S5b control elicits its own answer for 45.4% of facts; that
  folds separate documents and not windows; that cross-entropy is not an entropy-free error
  measure either.
- **Setup details that were wrong or loose.** Fitting used 3,904 of the 3,906 windows (32
  chunks of 122). Position 0 is excluded unconditionally, and the 5× norm rule is applied at
  block outputs before the last. The second-lens rows add the raw and the centred norm, not
  one norm. The leverage penalty does not apply to the intercept.
- **The four method notes after the review:** check a frequency result for sensitivity to
  subject length; test numerator and denominator of a normalised spread separately; split a KL
  gain and hold the model's output entropy fixed; give a gain over a baseline an absolute
  condition.

### What it means for H0–H10 / gates

Nothing changes. The note states the position reached on 2026-11-12 with more care: none of
the three tests of the epistemic reading met its criterion, the frequency test is uninformative
by its own check, and the prompt results are mixed.

### Decisions taken

No numbered decision. Choices made in writing, all reversible:

- **Four method notes, not two.** The two of A1 and the frequency confound of A3 were already
  planned; the absolute-condition note was promoted on Codex's advice when the calibration
  note was cut.
- **Three statements are flagged in the note as resting on notes and not on kept output:** the
  size of the sink positions' norms, the false zeros of the count API's defaults, and the
  lens-form side test of Phase A.

### Open questions

1. Whether to show the note to someone outside. Codex's view: fit for private technical
   feedback as a marked draft. The prior-art reads of [`01`](01-related-work-and-novelty.md) §7
   are owed before any submission or claim of novelty.
2. A4 on `pythia-1.4b`, as before: a download and a decision on the disk cap.
3. Carried over: the guard reads the wrong memory figure; the designed-mix S0; the NaN in
   `a1_utility`'s secondary transfer output.

### Review by Codex (`gpt-6.1-sol`)

**First pass (eighth message), on the first draft**

- **Numbers.** It checked every cell of the tables for S1, S5a, S5b, the flag tests, the second
  lens and the KL split against the saved outputs, and the numbers of the method notes. One
  misattribution (above) and several loose attributions; no other discrepancy in those tables.
- **Overstatement.** Thirty-one sentences, each with replacement wording. All were accepted,
  most of them in its wording.
- **Method notes.** Keep the length check, the numerator/denominator test and the KL split;
  cut the calibration note; keep the absolute-condition note.

**Second pass (ninth message), on the revision.** Bounded: were the corrections applied, are
the new numbers right, and at most ten remaining overstatements.

- **No wrong new number.** It reproduced the 1,989,662 fitting positions, the 2.5% top-token
  rate, the 105 answered prompts, the 242 shared windows and the purged gains.
- **Two corrections were incomplete** (the exclusion rule; "raises" in an open question),
  four definitions needed tightening, and three sentences still claimed too much. All applied.
- **It was not a second full audit,** and the note says so.

---

## 2026-11-12 — The norm of the estimate holds on untouched text and in a KL-trained lens; the ensemble adds 1% to 3% beyond it, except at layer 8 of the KL-trained lens

### What was done

Open questions 1 and 2 of the sixth entry of 2026-11-11; Artem said to continue. Two things were
untested: whether the norm of a single translator's estimate holds as a flag feature with the
risk model frozen first, and whether any of it depends on the translator being a ridge
regression onto the final state. `EleutherAI/pythia-410m`, CPU, the Phase A ridge lens unchanged.

- **Unused text exists.** The ridge fit read 1,793 of the 9,000 fitting-side documents
  (`lens.meta["docs_used"]`). The other 7,207 were never read by any fit or experiment. The test
  text is the next 399 of them (`front[1793:2192]`): 884 windows, 24 positions per window,
  21,216 positions from 398 documents. Checked here from the document order: no overlap with
  the fitting documents or with the 1,000 held-out documents.
- **A second lens, trained on the tuned-lens objective** (`experiments/a1_norm_train.py`,
  docstring `13d332589740b0d1`). Layers 8, 14 and 19. One translator on all the data and 16
  bootstrap members per layer, with the same text, the same chunks and the same bootstrap
  counts as the ridge ensemble (re-solving ridge members 0 and 15 from the counts reproduces
  them to 3e-08). Form `h + [h, 1]·W`, `W` zero at the start, so it starts as the logit lens.
  Loss: KL(model ‖ lens), weighted per member by its bootstrap counts. 128 positions per
  fitting window, 499,712 in all; one pass, batches of 1,024, 488 steps, the same batch order
  for every member. A pilot on one sixteenth of the windows chose between SGD with Nesterov
  momentum (rate 1.0, clipped) and Adam (rate 0.001) by summed validation KL.
- **Measurement** (`experiments/a1_norm_measure.py`, `41d3b3b4c78b9371`). Everything
  `a1_fresh_measure.py` stores, for the ridge ensemble at layers 8–20 and for the KL-trained
  ensemble at 8, 14 and 19. New per position: the norm of the single translator's estimate
  after its coordinate mean is removed (`s_cnorm`), that mean, the same for the ensemble mean,
  and the members' spread after the final LayerNorm (`ln_spread`).
- **Analysis** (`experiments/a1_norm_analysis.py`, `48ecd21952f57c69`). A layer passes a
  comparison at the strong level if the fuller model leaves at least 5% less KL at 20%
  rejection with the interval above zero, and itself leaves at most 95% with the interval below
  100%. Weak level: 2% and 98%.
  - **Part R, ridge lens, layers 8–20, frozen.** Four risk models fitted on all 21,216
    positions of the sixth entry and applied unchanged: BASE1, BASE1 + norm, FULL1, FULL1 +
    norm. R-i: the norm against BASE1 ("confirmed" at 7 of 13 strong). R-ii: the four
    disagreement measures once the norm is in ("adds beyond the norm" at 7 strong; "adds
    nothing material" if the interval's upper end is below 5% at 7). R-iii: FULL1 against
    BASE1, Rule B of the sixth entry.
  - **Part X, both lenses, layers 8, 14, 19, new positions only.** Five folds by document;
    training positions that share a window with a scored position are removed. B0, BN (B0
    plus the raw and the centred norm), F0 (B0 plus the four measures), FN. X-i: BN against
    B0. X-ii: FN against BN. X-iii: F0 against B0. A label needs 2 of 3 layers. A KL-lens
    layer counts only if that lens's mean KL is below the ridge lens's.
  - **Written beforehand.** Ridge: R-i confirmed (4% to 8%), R-ii nothing material (0% to 2%),
    R-iii useful; X-i norms useful, X-ii nothing material, X-iii useful. For the KL-trained
    lens no expectation, and a fixed reading of each combination of labels.
- **Who did what.** Specs and rules: main session, as the three docstrings; all three hashes
  unchanged after implementation. Implementation and runs: an Opus sub-agent. It tested the
  analysis on four synthetic cases (norm only; ensemble signal; none; a KL lens worse than
  ridge), each of which gave the intended labels, recorded the hash of the whole analysis file
  (`3da4be1cd06ad38a`) before any training, and ran each script once. Review: Codex.
- **Runs.** Training 222 minutes on CPU (cache 45, pilot 21, ensemble 151), peak memory 15.4
  GiB. Measurement 60 minutes. Decoder against the model head: 3.9e-05. Sink positions 0.46%.
  `D_h` equals raw spread over norm exactly for both ensembles. All asserted checks passed.
- **Checked here.** Every Part R cell at all 13 layers and every Part X cell for both lenses,
  recomputed with code that imports nothing from the project, match the log to three decimals.
  File times: the analysis file was last written 15 minutes before training began.
- **Exploratory, after the output was seen:** `experiments/a1_norm_explore.py`
  (`9c4f017b6d083d7b`, main session).
- **Outputs.** `results/phaseA/kl_lens_K16_seed0.pt`, `a1_norm_train.log`,
  `a1_norm_measures.npz`, `a1_norm_measure.log`, `a1_norm_analysis.log`, `a1_norm.json`,
  `a1_norm_explore.log`.

### Deviations from the written plan

None that changes a registered number.

- **One option was added to the training script after its spec was frozen and before any
  training:** `--require-below-ridge 2`. If the pilot winner had not been below the ridge
  translator's validation KL at 2 of 3 layers, the run would have stopped without writing a
  lens. It also prints the pilot's validation KL at four points of the schedule. Reason: the
  tuned-lens paper, read after the spec was written, says its earlier lenses were "severely
  undertrained". The guard did not fire (3 of 3).
- **The training recipe is not the paper's.** The spec was written from memory. The paper
  (arXiv 2303.08112 v6, main text read): SGD with Nesterov momentum, rate 1.0 decaying linearly
  over 250 steps, clipping at norm 1, 2^18 tokens per step, weight decay 1e-3. Here: 1,024
  positions per step, 488 steps, no weight decay, Adam chosen by the pilot. This lens saw about
  0.5 million positions once. It is a lens trained on the paper's objective, not the paper's
  lens.
- **Two expectations were missed by a small margin.** R-ii reached 2.7% where 0% to 2% was
  written. X-ii for the ridge lens came out "adds a little", one label above the expected
  "adds nothing material".
- **Readings the implementer made and flagged:**

| Spec | Done |
|---|---|
| Pilot comparison with the ridge translator | Through the same float32 code as the candidates; agrees with the float64 decoder within 4.4e-04 nats |
| `ln_spread`: "after the final LayerNorm" | The model's full final LayerNorm, with its weight and bias |
| Leverage for the KL-trained lens | The ridge leverage; it is a property of the state |
| Check 4 (a random ranker removes nothing) | Applied in Part R only, where the spec defines the ranker |
| Analysis options not specified | `--new`, `--fresh`, `--counts`, `--json`, added for the synthetic tests |
| Log of the measurement | Warnings and timing went to a scratch file, not into the log |

- **Not tested:** the label code when exactly 2 of the 3 KL-lens layers are valid. It did not
  occur.

### Results

**The KL-trained lens.** Mean validation KL in the pilot, then mean KL on the new text:

| Layer | Logit lens | Ridge | SGD | Adam | New text: ridge | New text: KL-trained |
|---|---|---|---|---|---|---|
| 8 | 6.150 | 3.636 | 2.219 | 2.235 | 3.910 | 2.564 |
| 14 | 3.590 | 1.988 | 1.319 | 1.257 | 2.110 | 1.361 |
| 19 | 1.669 | 0.721 | 0.772 | 0.591 | 0.774 | 0.635 |

- **Adam was chosen** (sum 4.084 against 4.310) and is below the ridge translator at all three
  layers. The KL-trained lens is valid at all three layers.
- **SGD at the paper's rate ended above the ridge translator at layer 19** and was above the
  logit lens there a quarter of the way through.
- **The members' mean reading is slightly worse than the all-data translator** (2.608, 1.387,
  0.644). For the ridge lens it is slightly better (3.882, 2.102, 0.769).
- **The KL-trained members disagree more.** Median `U_epi` 0.049, 0.024, 0.007 nats against
  0.013, 0.008, 0.003 for ridge.

**Part R, the frozen risk models on untouched text.** Share of the mean KL left among the kept
positions at 20% rejection, and the three gains:

| Layer | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|
| BASE1 | 0.950 | 0.934 | 0.935 | 0.896 | 0.872 | 0.798 | 0.813 |
| BASE1 + norm | 0.888 | 0.887 | 0.869 | 0.849 | 0.826 | 0.757 | 0.748 |
| FULL1 | 0.878 | 0.875 | 0.859 | 0.839 | 0.812 | 0.736 | 0.747 |
| FULL1 + norm | 0.874 | 0.873 | 0.859 | 0.834 | 0.808 | 0.737 | 0.741 |
| Oracle | 0.674 | 0.665 | 0.640 | 0.606 | 0.576 | 0.536 | 0.532 |
| R-i, the norm | 6.5% | 5.0% | 7.1% | 5.3% | 5.3% | 5.1% | 8.0% |
| R-ii, the ensemble beyond the norm | 1.6% | 1.6% | 1.1% | 1.7% | 2.2% | 2.7% | 1.0% |
| R-iii, the ensemble without the norm | 7.6% | 6.3% | 8.1% | 6.4% | 6.8% | 7.8% | 8.2% |

- **R-i: "confirmed".** Gain 4.3% to 8.0%; 11 of 13 layers at the strong level (layers 11 and
  15 reach 4.3% and 4.8%), 13 of 13 at the weak level. As expected.
- **R-ii: "the ensemble adds nothing material".** Gain 1.0% to 2.7%; no layer at the strong
  level, 3 at the weak level (16, 17, 18); the interval's upper end is below 5% at all 13. The
  interval's lower end is above zero at 9 of 13. As expected, except that the top of the range
  is 2.7%.
- **R-iii: "useful against a single translator",** 13 of 13, 5.8% to 8.2%. As expected. Without
  the norm in the baseline the ensemble looks useful a third time.
- **With the thresholds frozen as well** (18.5% to 21.2% of the new positions rejected): the
  norm 3.8% to 7.7%, the ensemble beyond it 1.4% to 2.8%.
- **Other rejection shares.** 10%: the norm 2.4% to 7.0%, the ensemble beyond it 0.1% to 1.4%.
  30%: 5.2% to 9.5% and 1.5% to 4.0%.
- **`D_h` alone beyond the norm:** −0.1% to 2.9%.
- **The raw norm is not the flag by itself,** as before: rejecting the lowest norms leaves
  0.90 to 0.96 of the KL, against 0.74 to 0.89 for BASE1 + norm.

**Part X, both lenses on the new positions.** KL left at 20% rejection, and the gains with
their 95% intervals:

| | Ridge 8 | Ridge 14 | Ridge 19 | KL-trained 8 | KL-trained 14 | KL-trained 19 |
|---|---|---|---|---|---|---|
| B0 | 0.951 | 0.900 | 0.799 | 0.854 | 0.761 | 0.705 |
| BN | 0.889 | 0.851 | 0.741 | 0.827 | 0.720 | 0.636 |
| F0 | 0.884 | 0.835 | 0.725 | 0.786 | 0.713 | 0.636 |
| FN | 0.881 | 0.832 | 0.723 | 0.786 | 0.706 | 0.627 |
| Oracle | 0.674 | 0.606 | 0.531 | 0.643 | 0.578 | 0.513 |
| X-i, the norms | 6.5% [5.5, 7.5] | 5.5% [4.2, 6.9] | 7.3% [5.4, 9.2] | 3.1% [1.2, 6.0] | 5.4% [4.1, 6.7] | 9.8% [7.4, 12.1] |
| X-ii, the ensemble beyond them | 0.9% [0.1, 1.7] | 2.3% [0.4, 4.2] | 2.4% [0.5, 4.2] | 4.9% [2.6, 7.6] | 1.9% [0.8, 3.1] | 1.4% [0.2, 2.7] |
| X-iii, the ensemble without them | 7.0% | 7.2% | 9.2% | 7.9% | 6.3% | 9.7% |
| Out-of-fold R², BN → FN | 0.14 → 0.18 | 0.17 → 0.21 | 0.29 → 0.31 | 0.28 → 0.40 | 0.44 → 0.48 | 0.46 → 0.49 |

- **Ridge: "norms useful", "adds a little", "useful without the norms".** The second label was
  expected to be "adds nothing material"; two of three layers reach the weak level.
- **KL-trained: "norms useful"** (strong at 14 and 19, weak at 8), **"adds nothing material"**
  (upper end below 5% at 14 and 19), **"useful without the norms"**. The reading fixed
  beforehand for this combination: the same picture in both constructions.
- **Layer 8 of the KL-trained lens does not fit that reading.** The norms add 3.1%. The
  ensemble adds 4.9% beyond them and the interval does not exclude 5%. `D_h` alone beyond the
  norms: 4.8% [2.6, 7.1]. With a linear risk model the ensemble's gain there is 5.7%
  [3.6, 7.9], which meets the strong level. The label follows the rule of 2 of 3 layers.
- **The raw and the centred norm are the same feature.** Rank correlation 1.000 in both
  lenses; removing the coordinate mean changes the norm by at most 0.4%. Either one alone
  gives the gain of both.
- **`D_h` is the members' spread after the final LayerNorm,** up to rank: correlation 0.996 or
  more with `ln_spread` at every layer of both lenses.
- **Between the two lenses.** Rank correlation of the two KLs 0.81 to 0.83; of the two `D_h`
  0.60 to 0.70; of the two norms 0.07 at layer 8, 0.53 at 14, 0.68 at 19.

### Exploratory (after the output was seen; `a1_norm_explore.py`)

All on the same 21,216 positions as the registered tests, with the Part X folds and purge.
Nothing here is a test.

**What the norm of a ridge estimate tracks.** Positions sorted into tenths by the norm of the
single ridge translator's estimate; lowest tenth → highest tenth:

| | Layer 8 | Layer 14 | Layer 19 |
|---|---|---|---|
| Squared norm of the true final state | 1,064 → 4,195 | 925 → 4,533 | 805 → 4,856 |
| Squared error of the estimate | 843 → 1,291 | 678 → 1,025 | 400 → 567 |
| Mean KL of the reading | 5.61 → 2.29 | 3.11 → 1.30 | 1.03 → 0.53 |
| Rank correlation of the norm with the relative state error | −0.63 | −0.72 | −0.68 |

- **The squared error of the state estimate grows by about half while the state's squared norm
  grows fourfold.** So the relative error falls as the norm grows, and the KL falls with it.
  This is a relative-error pattern, not a law of constant error.
- **Pooled over positions, the mean squared error is within 3.5% of the mean of
  ‖final state‖² − ‖estimate‖²** (1,085 against 1,049; 853 against 829; 460 against 449).
  Within tenths the two differ (layer 8: 843 against 512 in the lowest, 1,291 against 1,582 in
  the highest), so the pooled agreement is partly cancellation.
- **The KL-trained translator does not estimate the state.** Its squared error is 2,573, 2,092
  and 2,702, against a mean squared final norm of 2,440. Rank correlation of its norm with the
  final norm: 0.01, 0.45, 0.64 (ridge: 0.68, 0.80, 0.95). Its norms still add 3.1% at layer 8,
  so their value there does not come from tracking the final norm.

**The norm is not only a stand-in for the final norm or for the model's entropy.** Gain of the
two norms at 20% rejection when an oracle quantity is already in the baseline:

| Already in the baseline | Ridge 8 | Ridge 14 | Ridge 19 | KL-trained 8 | KL-trained 14 | KL-trained 19 |
|---|---|---|---|---|---|---|
| Nothing (X-i) | 6.5% | 5.5% | 7.3% | 3.1% | 5.4% | 9.8% |
| The true final norm | 4.1% | 5.9% | 1.5% | 1.7% | 2.4% | 2.2% |
| The model's output entropy | 3.3% | 5.2% | 6.5% | 0.1% | 2.6% | 5.8% |

**One translator of the other kind as the cheap alternative.** "Four numbers" are the other
lens's single-translator entropy, top probability, margin and norm:

| Lens whose error is flagged | The other lens's four numbers, beyond BN | The ensemble, beyond BN | The ensemble, beyond BN and the four numbers |
|---|---|---|---|
| Ridge, layers 8, 14, 19 | 7.0%, 11.2%, 7.1% | 0.9%, 2.3%, 2.4% | −0.1%, 0.5%, 0.7% |
| KL-trained, layers 8, 14, 19 | 1.3%, 0.9%, 0.1% | 4.9%, 1.9%, 1.4% | 3.7% [0.7, 7.5], 1.4%, 1.0% |

- **For the ridge lens, one KL-trained translator is worth more than the 16-member ensemble,**
  and the ensemble adds nothing after it (every interval includes zero).
- **For the KL-trained lens the ridge translator adds little,** and at layer 8 the ensemble
  keeps 3.7%.
- **At layer 8 of the KL-trained lens each measure alone carries most of the gain** beyond the
  norms: `D_h` 4.8%, `U_epi` 3.8%, `U_epi/U_tot` 3.8%, `D_z` 3.9%.

### Exploratory, after the review (`a1_norm_explore2.py`)

Codex split the layer-8 gain of the KL-trained ensemble into its two parts and found that all
of it came from the model's entropy. Reproduced here, then applied to every registered
comparison. KL is cross-entropy minus the model's output entropy, so the KL left among the kept
positions can fall for two reasons: the lens's cross-entropy is lower there, or the model is
less certain there.

**Ridge lens, Part R: share of each KL gain that comes from lower cross-entropy.**

| Layers | 8–11 | 12–16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|
| R-i, the norm | 0.06 to 0.27 | 0.62 to 0.77 | 0.47 | −0.12 | −1.24 | −1.63 |
| R-ii, the ensemble beyond the norm | 1.47 to 1.65 | 1.51 to 1.99 | 1.52 | 1.73 | 0.81 | 1.77 |
| R-iii, the ensemble without the norm | 0.44 to 0.69 | 0.81 to 1.03 | 0.99 | 0.91 | 0.01 | −0.11 |

- **The norm lowers the cross-entropy left by 0.2% to 0.8% at layers 8–11** (every interval
  includes zero), **by 1.3% to 2.3% at layers 12–16,** and makes it worse at layers 19 and 20
  (−1.9% [−2.9, −0.9] and −2.5% [−3.6, −1.4]). At layers 8–11 and 17–20 most or all of its KL
  gain comes from keeping positions where the model is less certain.
- **The ensemble's small gain beyond the norm is cross-entropy:** 1.1% to 1.7% at layers 8–18,
  0.3% at 19 and 20. A share above 1 means the model's entropy among the kept positions fell
  slightly.

**KL-trained lens, Part X: the cross-entropy left gets worse in every comparison.**

| | Layer 8 | Layer 14 | Layer 19 |
|---|---|---|---|
| X-i, the norms | −0.9% | −0.4% | −2.2% |
| X-ii, the ensemble beyond them | −1.7% [−2.9, −0.3] | −1.1% [−2.0, −0.3] | −0.6% |
| X-iii, the ensemble without them | −2.6% | −1.6% | −2.7% |
| Mean model entropy of the kept positions: B0 → BN → FN, nats | 2.13 → 2.24 → 2.42 | 2.09 → 2.16 → 2.22 | 2.07 → 2.17 → 2.19 |

- **Every KL gain of the KL-trained lens comes from keeping positions where the model is less
  certain,** the layer-8 gain of the ensemble included (share from cross-entropy −0.69).
- **With the model's output entropy added to both sides, the ensemble's gain beyond the norms
  is** 0.4% [−0.9, 1.8], 1.0% [0.1, 1.8] and 0.5% [−0.7, 1.5] for the KL-trained lens. At
  layer 8 it is now small and its interval includes zero. For the ridge lens it is 1.0%, 1.8%
  and 1.3%, and all three intervals reach zero. The model's output entropy is not available
  to someone who has only layer 8, so this explains the gain; it does not cancel it.

**With cross-entropy as the error to be flagged** (risk models fitted to it, same folds):

| Gain at 20% rejection | Ridge 8 | Ridge 14 | Ridge 19 | KL-trained 8 | KL-trained 14 | KL-trained 19 |
|---|---|---|---|---|---|---|
| The norms | 0.9% | 0.5% | 0.2% | −0.1% | 0.0% | 0.1% |
| The ensemble beyond them | 1.2% [0.4, 2.0] | 1.2% [−0.2, 2.9] | 0.3% | 0.0% | 0.2% | 0.3% |
| The ensemble without them | 1.8% | 1.1% | 0.1% | 0.0% | 0.1% | 0.4% |

Each of these has a point estimate below 2%. Norms and ensemble together, against B0, reach
2.1% [1.2, 3.0] at ridge layer 8 and 1.8% [0.4, 3.4] at layer 14. For the KL-trained lens every
interval includes zero, the combined one too.

**Direction (Codex's test, reproduced).** Within each of 20 bins of the true final norm, rank
correlation of the estimate's norm with the cosine between estimate and final state:

| | Layer 8 | Layer 14 | Layer 19 |
|---|---|---|---|
| Ridge: bins with a positive correlation; median | 20 of 20; +0.41 | 20 of 20; +0.53 | 20 of 20; +0.39 |
| KL-trained: the same | 12 of 20; +0.06 | 7 of 20; −0.05 | 0 of 20; −0.51 |

- **For the ridge lens a larger estimate points more accurately even at a fixed size of the
  true state.** In the same bins its norm goes with lower KL in 19, 20 and 19 of 20.
- **The KL-trained lens does not share this.** At layer 19 a larger estimate is less aligned
  with the final state in every bin, and its reading is still better (20 of 20 bins).

**Bootstrap members.** Each holds 17 to 24 of the 32 chunks; effective sample size 42% to 62%
of the all-data fit. That the members' mean reading is worse than the all-data translator
follows from this and says nothing about convergence.

### What it means for H0–H10 / gates

- **The norm is now a result, for KL as the error.** Open question 1 of the sixth entry is
  answered: with the risk model frozen first, the norm of a single ridge translator's estimate
  leaves 4.3% to 8.0% less KL at 20% rejection on documents nothing had read.
- **The withdrawal of the ensemble claim stands for the ridge lens.** Once the norm is in, the
  ensemble adds 1.0% to 2.7%. The rule's label is "adds nothing material". The plain
  description is small and probably not zero: the lower end of the interval is above zero at 9
  of 13 layers, and those are 13 pointwise intervals, not 13 confirmations.
- **Open question 2 is answered in part.** A lens trained on the KL objective gets the same
  three labels by the rule of 2 of 3 layers. The reading fixed beforehand, "the same picture in
  both constructions", is recorded and not adopted, for three reasons:
  - layer 8 of the KL-trained lens is an exception: a positive gain of the ensemble whose size
    relative to 5% is unresolved;
  - the ridge lens's own label in Part X was "adds a little", not the expected "adds nothing
    material";
  - the two translators are not doing the same thing. For ridge a larger estimate points more
    accurately at the final state; for the KL-trained one it does not.
- **The comparison of the two lenses is not a change of objective alone.** The KL-trained lens
  saw 128 sampled positions per window where ridge used every position, has no explicit
  regularisation, and was trained for one pass. It tests dependence on the construction.
- **What the KL gains are made of changes how to read every flag result so far (exploratory).**
  Higher model entropy among the kept positions accounts for much of the fall in the KL left:
  - for the norm in the ridge lens, most of it at layers 8–11 and 17–20; lower cross-entropy
    accounts for most only at layers 12–16;
  - for the KL-trained lens, all of it in every comparison; none of the tested additions
    lowers the cross-entropy left;
  - the ensemble's small gain beyond the norm in the ridge lens is the exception: it is
    mostly cross-entropy, 1.1% to 1.7% at layers 8–18, with the interval above zero at 7 of
    those 11 layers.

  This is an arithmetic split of a real KL gain. The flags never see the model's output
  entropy, and the split does not show that they estimate it.
- **With cross-entropy as the error, no single addition gains 2%.** Small positive effects
  remain for the ridge lens; none is detected for the KL-trained lens. The fourth and sixth
  entries said the gain was specific to KL. This entry says why.
- **The link to A2.** The norm and the disagreement at layer `l` carry information about how
  certain the model will be at its output, beyond the lens's own entropy. That is the pattern
  of A2 (disagreement is higher where the model commits), seen through a flag.
- **Not established:**
  - the mechanism. The ridge pattern fits "a larger estimate has a smaller relative error";
    it is not a law of constant error, and the norms add 4.1% and 5.9% at layers 8 and 14 even
    with the true final norm known. No intervention was made;
  - whether the layer-8 disagreement of the KL-trained ensemble reflects sensitivity to the
    data or the path of a one-pass optimisation. The saved weights cannot tell;
  - that any of this holds for a lens trained with the paper's recipe, or on another model.
- **A1 after this entry.** Disagreement predicts lens KL, replicated on a third set of
  positions. As a flag for KL, most of what it adds is available from one translator's norm.
  As a flag for cross-entropy, neither adds 2%.
- **Nothing changes for H1 or G2.**

### Decisions taken

No numbered decision. Two choices made in this session, both reversible:

- **No further experiment on the flag line was started.** Codex's proposed control at layer 8
  (bootstrap weights crossed with batch order, a longer budget) and the sweep over layers
  4–12 were dropped. The gain they would explain is small, depends on the error measure, and
  becomes unresolved once the model's entropy is known. This is a use of five hours of CPU
  not spent; the question about optimisation stays open.
- **[`11-artifacts.md`](11-artifacts.md) A1 was updated to match.**

### Open questions

1. Whether to write the negative/methods note now. Codex recommended it in both reviews and so
   does the main session. Artem's call.
2. A2 is where the remaining signal points: does disagreement, or the norm, at layer `l` say
   something about what the model will be certain of that the lens's own entropy does not?
   The experiment that decides it is A4, on a model that knows a useful share of the facts. It
   needs a download and a decision on the disk cap.
3. Full-text reads. *Confidence Regulation Neurons* §5 and appendices, and the tuned-lens
   paper's appendices, are unread; both stay `[ABS]`. Three `[SNIP]` items were added to
   [`01`](01-related-work-and-novelty.md) on 2026-11-12. Nothing here may be called new.
4. Carried over: the guard reads the wrong memory figure; stale "Next actions" in the README;
   the designed-mix S0; the NaN in `a1_utility`'s secondary transfer output.

### Review by Codex (`gpt-6.1-sol`)

Sixth and seventh messages of the same conversation; full text in
`results/phaseA/review_codex_2026-11-12.txt`. Every number of its own quoted below was
reproduced here.

**Confirmed**

- **The implementation follows the three specs.** Bootstrap weighting of the loss, the pilot
  split, the schedule, the shared batch order; the guard added after the freeze only decides
  whether the final run starts. The new documents share nothing with the fitting documents or
  the held-out 1,000. Frozen fits, thresholds, the purge, labels and validity are as written.
- **Its own recomputation matches** Part R at layers 8 and 19 and Part X for the KL-trained
  lens at all three layers, and later the split of the gains at four cells.

**Found by Codex**

- **The layer-8 gain of the KL-trained ensemble is all model entropy.** The cross-entropy of
  the kept set gets worse by 1.7% [0.3, 2.9] while its mean model entropy rises from 2.24 to
  2.42 nats. This became the second exploratory section.
- **The direction test** in the same section.

**Criticisms accepted**

- **"Only the objective differs" is wrong.** Said above.
- **The fixed reading is "reproducibly generated but scientifically overbroad".** Recorded,
  not adopted.
- **"Weak" at KL-trained layer 8 is a statement about size.** The norm's gain there has an
  interval above zero.
- **The mechanism draft was too strong.** The error grows by 53% across tenths, it is not
  constant; the pooled identity hides gaps within tenths; "informative only where it tracks
  the final norm" is false at layer 8; the final LayerNorm makes the norm unidentifiable from
  the output, which is not the same as independent of it. All corrected above.
- **"Nothing adds 2%" was false for the combined addition** (2.1% at ridge layer 8).
  Corrected above.
- **"Gone" overstated the oracle result.** Now "small and its interval includes zero".
- **The validity rule is a quality screen.** A KL-trained layer that failed it would not have
  been shown to be untrained. All three passed.
- **Two decoded translators are not automatically cheaper than `D_h`:** a second unembedding
  can cost more than several affine maps. The two-translator baseline stays a candidate, not a
  recommendation.

**What it would do next, in its order (after the seventh message)**

1. Stop the flag experiments and write the negative/methods note, keeping the small positive
   ridge effects and the open optimisation question in it.
2. Drop the optimisation control, as a decision about resources and not as an answer.
3. Drop the early-layer sweep, further mediation tables and larger ensembles.

**Its one-sentence claim:** on `pythia-410m`, norm-aware single-translator baselines leave
mostly small ensemble gains for predicting lens KL, the larger KL improvements often reflect
retaining higher-entropy model outputs rather than lower cross-entropy, and none establishes
model epistemic uncertainty.

---

## 2026-11-11 (sixth entry) — A1 on fresh text: both fixed rules pass; one number from a single translator then removes the gain

### What was done

Open question 1 of the fourth entry; Artem said to run it. The usefulness test of the fourth
entry had two gaps: its positions were the ones A1 was found on, and its baseline used the
ensemble's own entropy. This pass uses text no experiment had touched and stores the reading of
a single translator. `EleutherAI/pythia-410m`, CPU, Phase A lens unchanged.

- **Text.** The 884 held-out windows after the ones G0 and S0 used (windows 1152–2035 of the
  2,036 in the held-out stream). 24 positions per window: 21,216 positions from 400 documents
  (ids 596–998). Positions of the one document that straddles the boundary with S0 are excluded.
- **Stored per position and layer 8–20.** Every ensemble quantity of S0, leverage, the norm of
  the ensemble's mean estimate, the raw spread, the raw error and their cosine. For the single
  translator fitted on all the data (`lens.predict_point`), decoded as the members are: entropy,
  top probability, margin between the top two, KL to the model, loss, top-token agreement, state
  error, and the norm of its estimate of the final state (`s_est_norm`).
- **Part A.** The registered BASE and FULL flags of `a1_utility.py`, fitted on all 49,152 S0
  positions and applied unchanged. **Rule A:** a layer passes if FULL leaves at least 5% less KL
  than BASE at 20% rejection with the interval above zero, and FULL itself leaves at most 95% of
  the KL with the interval below 100%. "Confirmed" at 7 or more of 13 layers; "weakly confirmed"
  with 2% and 98%. The second condition is the repair to the transfer rule of the fourth entry.
  Written beforehand: confirmed, with a gain near 6% to 8%.
- **Part B.** Target: KL(model ‖ single-translator reading). BASE1: the single translator's
  entropy, top probability and margin, leverage, token rarity. FULL1: BASE1 plus `U_epi`,
  `U_epi/U_tot`, `D_h`, `D_z`. Five folds by fresh document. **Rule B:** the same pass
  condition; "useful against a single translator", "weak" or "nothing". No expectation stated.
- **Who did what.** Specs and rules: main session, as the docstrings of
  `experiments/a1_fresh_measure.py` (`d0653a1e49cabf9c`) and `a1_fresh_analysis.py`
  (`5976d343918c2fab`); both hashes unchanged after implementation. Implementation and runs: an
  Opus sub-agent. It tested the analysis on synthetic data (planted signal: both labels pass at
  13 of 13; none: "not confirmed" and "nothing"), recorded the hash of the whole analysis file
  (`c185b40da72c937c`) before the model saw the text, and ran each script once. Review: Codex.
- **Run.** 51 minutes on CPU, 16 threads (forward pass 11, lens reads 40). Decoder against the
  model head: 3.5e-05. Sink positions 0.46%. All asserted checks passed.
- **Checked here.** The Part A table at all 13 layers and three Part B cells, recomputed with
  code that imports nothing from the project, match the log to three decimals.
- **Exploratory, after the output was seen:** `experiments/a1_fresh_explore.py`
  (`d5b8ac9a03cd5889`, main session), E1–E8.
- **Outputs.** `results/phaseA/a1_fresh_measures.npz`, `a1_fresh.log`, `a1_fresh_analysis.log`,
  `a1_fresh.json`, `a1_fresh_explore.log`, `a1_fresh_explore.json`.

### Deviations from the written plan

None that changes a registered number. Readings the implementer made and flagged:

| Spec | Done |
|---|---|
| Frozen threshold: "report the share rejected, the error left and the gain" | Also printed a Rule A label for it |
| `decompose()` check "for the first batch" | Run on the first batch of every layer, as S0 does |
| Analysis options not specified | `--fresh`, `--s0-dir`, `--json`, added for the synthetic test |

The measurement was run without `-B`, so Python wrote one bytecode file under
`experiments/__pycache__/`.

### Results

**Part A, the frozen flag on fresh text: "confirmed", 13 of 13 layers.** Share of the mean KL
left among the kept positions at 20% rejection:

| Layer | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|
| BASE | 0.949 | 0.930 | 0.934 | 0.902 | 0.876 | 0.816 | 0.830 |
| FULL | 0.873 | 0.876 | 0.862 | 0.843 | 0.813 | 0.756 | 0.764 |
| Oracle | 0.673 | 0.664 | 0.642 | 0.615 | 0.585 | 0.550 | 0.542 |
| Gain of FULL | 7.9% | 5.8% | 7.7% | 6.5% | 7.2% | 7.4% | 8.0% |

- **Gain 5.8% to 8.0%,** interval above zero at every layer. On the S0 positions it was 5.9% to
  8.2%. The expectation written beforehand was met.
- **With the S0 threshold frozen as well:** FULL rejects 19.0% to 20.7% of the fresh positions;
  gain 5.7% to 8.3%, 13 of 13.
- **10% rejection: "weakly confirmed"** (2.8% to 6.5%; 2 layers reach 5%). **30%: "confirmed"**
  (9.4% to 12.2%).
- **BASE plus `D_h` alone: "confirmed"** at 12 of 13 (4.8% to 7.8%).
- **Top-token mismatch: "not confirmed"** (0.2% to 1.3%). **Cross-entropy: "not confirmed"**
  (0.0% to 1.7%). The gain is specific to KL, as in the fourth entry.

**Part B, against a single translator: "useful against a single translator", 13 of 13.**

| Layer | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|
| BASE1 | 0.950 | 0.929 | 0.937 | 0.908 | 0.880 | 0.819 | 0.837 |
| FULL1 | 0.877 | 0.876 | 0.866 | 0.846 | 0.819 | 0.765 | 0.768 |
| Oracle | 0.673 | 0.664 | 0.641 | 0.614 | 0.583 | 0.550 | 0.541 |
| Gain of FULL1 | 7.7% | 5.6% | 7.6% | 6.8% | 7.0% | 6.6% | 8.3% |

- **Gain 5.6% to 8.3%.** It closes 20% to 26% of the gap to the oracle. Out-of-fold R² for KL:
  BASE1 0.04 to 0.15, FULL1 0.17 to 0.23.
- **BASE1 plus `D_h` alone: "useful"** at 11 of 13 (4.7% to 8.2%). **With the raw spread in
  place of `D_h` in FULL1: "useful"** at 10 of 13 (4.1% to 8.5%).
- **10%: "weak"** (2.5% to 6.3%). **30%: "useful"** (9.0% to 11.0%). **Top-token mismatch and
  cross-entropy: "nothing"** (0.2% to 1.4%; 0.1% to 1.5%).
- **The single translator's reading is nearly the ensemble's.** Mean KL differs by less than 1%
  at every layer; rank correlation of the two KLs 0.999 to 1.000, of the two entropies the same.

### Exploratory (after the output was seen; `a1_fresh_explore.py`)

**One more single-translator number in the baseline removes the gain.** `s_est_norm` is the
norm of the single translator's estimate of the final state, before the final LayerNorm. It
costs nothing extra. Gain at 20% rejection, target and folds as in Part B, pass as in Rule B:

| Comparison | Gain, layers 8–20 | Layers passing |
|---|---|---|
| FULL1 against BASE1 (registered) | 5.6% to 8.3% | 13 |
| BASE1 + norm against BASE1 | 4.7% to 8.4% | 12 |
| FULL1 + norm against BASE1 + norm | 0.3% to 1.6% | 0 |
| BASE1 + norm + `D_h` against BASE1 + norm | −0.1% to 1.5% | 0 |
| BASE1 + norm + raw spread against BASE1 + norm | 0.0% to 1.3% | 0 |
| FULL1 + norm against FULL1 | −0.9% to 0.5% | 0 |
| BASE1 + raw spread against BASE1 | −0.7% to 1.3% | 0 |
| BASE1 + `D_h` against BASE1 | 4.7% to 8.2% | 11 |
| Ensemble flag, ensemble's own norm in both: FULL + norm against BASE + norm | 0.2% to 1.8% | 0 |
| The model's output entropy in both | 3.3% to 6.2% | 8 |
| Norm and the model's output entropy in both | −0.3% to 1.5% | 0 |

- **`D_h` is exactly the raw spread divided by the norm of the ensemble's mean estimate**
  (difference zero in the arrays), and that norm has rank correlation 1.00 with `s_est_norm`.
  The raw spread alone adds nothing as a flag; the norm alone adds what `D_h` adds.
- **The normalised measures are tied to the norm.** With BASE1 fixed, partial rank correlation
  with `s_est_norm`: `D_h` −0.73 to −0.78, `D_z` −0.63 to −0.68, `U_epi` −0.51 to −0.57,
  `U_epi/U_tot` −0.53 to −0.58, raw spread +0.09 to +0.30.
- **What the norm tracks.** Rank correlation with the norm of the true final state +0.69 to
  +0.96, with the model's output entropy +0.42 to +0.64.
- **The raw norm is not the flag by itself.** Rejecting the lowest norms leaves 0.886, 0.911,
  0.930, 0.966 of the KL at layers 8, 12, 16, 20, against 0.877, 0.866, 0.819, 0.768 for FULL1.
  It works inside the fitted model, with the other baseline features.
- **Robustness.** Separate code and another fold seed: 0.6%, 1.4%, 0.9%, −0.2% left for the
  ensemble at layers 8, 12, 16, 20. A linear risk model: −0.3%, 0.8%, 0.6%, 2.2%. Codex, layers 8
  and 19: 0.4% and 0.1% at 10% rejection, 1.2% and 1.3% at 30%; 0.5% and 0.8% with windows shared
  between folds removed from training (reproduced here); linear model at layer 19 2.3% [0.9, 4.2].

**A1 itself with the norm held fixed (E6, E8).** Partial rank correlation of disagreement with
the single translator's KL, BASE1 fixed, then BASE1 and the norm fixed:

| Layer | `U_epi` | `U_epi/U_tot` | `D_h` | `D_z` | Raw spread |
|---|---|---|---|---|---|
| 8 | +0.25 → +0.08 | +0.24 → +0.05 | +0.34 → +0.14 | +0.30 → +0.11 | +0.06 → +0.10 |
| 14 | +0.21 → +0.06 | +0.18 → +0.04 | +0.31 → +0.15 | +0.25 → +0.10 | +0.04 → +0.12 |
| 18 | +0.18 → +0.12 | +0.13 → +0.09 | +0.17 → +0.17 | +0.14 → +0.12 | +0.13 → +0.17 |
| 20 | +0.17 → +0.11 | +0.11 → +0.08 | +0.08 → +0.06 | +0.08 → +0.05 | +0.03 → +0.08 |

- **Natural text:** over the four measures and 13 layers, +0.08 to +0.34 before and +0.03 to
  +0.19 after. Through layer 14 every measure loses more than half of its association. The loss
  shrinks with depth: at layers 18–20 `D_h` and `D_z` lose 0.00 to 0.04.
- **Fact prompts (S5b, 454 facts; lens entropy, top probability, leverage fixed; median over
  layers 8–20).** At the subject token `D_h` goes from +0.36 to +0.07 after another fact and
  from +0.38 to +0.06 on the "answer" prompt. At the last token it stays: +0.21 to +0.17 and
  +0.23 to +0.19, and the raw spread itself has +0.16 and +0.20 there.

**What the registered gain is made of (E1, E2).** KL is cross-entropy minus the model's output
entropy. For the frozen Part A flags, the share of the KL difference between FULL's and BASE's
kept sets that comes from lower cross-entropy:

| Layers | 8–10 | 11–17 | 18 | 19 | 20 |
|---|---|---|---|---|---|
| Share from cross-entropy | 0.57 to 0.68 | 0.81 to 1.14 | 0.50 | −0.39 | −1.24 |

- **The rest comes from keeping positions where the model's entropy is higher.** At layer 20
  the cross-entropy of FULL's kept set is worse than BASE's (−1.9% [−2.9, −0.9]).
- **With the BASE features fixed, every measure has a rank correlation of −0.20 to −0.40 with
  the model's output entropy** at every layer. The S0 finding of 2026-11-10 holds on fresh text.

**Overlap of the rejected sets (E4).** BASE and FULL: Jaccard 0.28 to 0.48. Frozen FULL of Part
A and cross-fitted FULL1 of Part B: 0.78 to 0.91.

### What it means for H0–H10 / gates

- **Part A is an out-of-sample confirmation of the flag as registered.** That statement is about
  that flag against that baseline.
- **Part B passes its rule and adds little independent evidence.** The single translator is a
  separate fit and its reading is not literally the ensemble mean's, but the two are nearly the
  same on this text, so Part B is close to a second run of Part A.
- **The baseline in both rules was too weak, and that was a fault of the spec.** It left out the
  norm of the translator's estimate. The fifth entry had already shown that this norm drives
  part of what `D_h` does.
- **The claim that an ensemble is useful for flagging lens error is withdrawn.** On this model,
  this ridge lens and this KL target, adding the single translator's predicted-state norm to the
  baseline removes most of the ensemble's measured advantage. Under the registered design the
  rest is 0.3% to 1.6% at 20% rejection and no layer meets the rule.
- **Not established:**
  - that disagreement holds only norm information. Partial correlations of +0.03 to +0.19
    remain, the raw spread keeps +0.16 to +0.20 at the last token of fact prompts, and a linear
    model leaves about 2% at layers 19–20;
  - that the raw norm is the same flag. It is not, without the fitted model;
  - why the decoded measures follow the norm. The final LayerNorm centres before it scales, so
    "they inherit it through LayerNorm" is a guess. For `D_h` the reason is its definition.
- **The norm as a signal is exploratory.** It was chosen after these data were seen. It needs a
  frozen test on new text before it is called a result, and none of the held-out stream is left.
- **A1 after this entry.** The association of disagreement with lens KL is replicated out of
  sample. Most of its value as a flag is redundant with a number one translator already has.
- **The S5a and S5b falls in `D_h` are partly the denominator.** Codex's exact decomposition of
  the mean change in log `D_h`, told against other (reproduced here): at the subject token,
  layer 17, 80% is the norm; at the last token, layer 17, 49%; the rise at the last token,
  layer 10, is raw spread (95%). The same split holds for the wrong and chain prompts (79% to
  80%; 43% to 49%).
- **Nothing changes for H1 or G2.**

### Decisions taken

None. The description of A1 in [`11-artifacts.md`](11-artifacts.md) was changed to match.

### Open questions

1. Does the norm hold as a flag feature on new text, with the baseline frozen first? It needs
   text from outside the held-out stream.
2. Does any of this depend on the translator being a ridge regression onto the final state?
   Codex's proposal: a lens trained on cross-entropy, a frozen baseline with the raw and the
   centred norm of the estimate, three layers fixed in advance (8, 14, 19), unused documents.
3. Is the link between the norm, the final LayerNorm and confidence already published?
   *Confidence Regulation Neurons in Language Models* (Stolfo et al., arXiv 2406.16254, NeurIPS
   2024) `[ABS]`: the abstract says entropy neurons write onto an unembedding null space, change
   the residual stream norm with little direct effect on the logits, and act through the final
   LayerNorm scale. Codex says the paper shows this in Pythia; that is its reading of the full
   text and was not verified here. Not to be cited as prior art until read in full.
4. Whether the programme continues, and whether the negative/methods note is written now.

### Review by Codex (`gpt-6.1-sol`)

Fifth message in the same conversation; full text appended to
`results/phaseA/review_codex_2026-11-11.txt`. Every number of its own quoted below was
reproduced here.

**Confirmed**

- **The implementation follows both specs:** window boundary, document exclusion, sampling,
  the single-translator decode, the frozen fit and frozen threshold, folds, bootstrap, both
  pass conditions, the five checks. No leakage between S0 and the fresh positions.
- **Its own recomputation matches** all 13 Part A gains and the Part B and norm cells at layers
  8 and 19.
- **`s_est_norm` is a legitimate layer-`l` feature.** It is the norm of
  `h_l + [h_l, 1] W_all[l]`; the final state does not enter it.
- **The comparison is fair to disagreement:** both sides get the norm and the same design.

**Criticisms accepted**

- **"A substantial baseline failure in the registered specification."** Said above.
- **Documents are separated, contexts are not.** 242 of the 884 windows hold positions from
  more than one fold (5,808 positions). Removing them from training leaves the conclusion.
- **Wording of the draft reading.** "The single reading is the ensemble mean reading" is false
  as stated. "A user gets the same flag from the norm" needs "inside the fitted baseline".
  "Shrinks by more than half" describes layers 8–14, not all cells. "About 1%" depends on the
  risk model and the rejection share. All four are corrected above.
- **The mechanism was overstated.** LayerNorm does not divide by the uncentred norm. Corrected
  above.
- **The fall at the last token in S5b is half numerator.** My draft said the late falls were
  "largely" the norm. That holds at the subject token only.
- **The norm–confidence link is not new** in general; whether this exact use is, it did not
  establish. Recorded as open question 3.
- **Limits:** intervals condition on the fitted scores; the hashes show the files are
  consistent, not when they were written; failing the 5% rule is not a gain of zero.

**What it would do next, in its order**

1. Write the negative/methods note now, keeping the registered pass and the exploratory
   reversal together.
2. If one more experiment: the one in open question 2.
3. Drop further sweeps, larger ensembles and more fact-prompt variants.

**Its strongest one-sentence claim:** in this bootstrap ridge-lens system, disagreement is not
validated as the model's epistemic uncertainty, and most of its apparent advantage for flagging
lens KL error disappears against a single translator's predicted-state norm.

---

## 2026-11-11 (fifth entry) — S5b: the S5a pattern replicates on fresh facts; a false statement reproduces it, and at depth so does a sentence that only mentions the subject

### What was done

The follow-up to S5a; Artem said to run it. S5a could not say what in "being told the fact"
moved lens disagreement. S5b repeats the comparison on facts no earlier experiment used and adds
three controls. `EleutherAI/pythia-410m`, CPU, Phase A lens unchanged.

- **Facts.** 454 PopQA facts in 15 relations, none of them among the 1,525 used by S1 and S5a:
  32 per relation, 6 for "mother", none for "color" (too few unused facts could be paired).
- **Five prompts per fact,** each an opening sentence followed by the same question, all five
  with exactly the same number of tokens. For f = (Rabun County, Clayton):

  | Prompt | Opening sentence | What it carries |
  |---|---|---|
  | told | The capital of Rabun County is Clayton. | A statement about the subject, true answer |
  | wrong | The capital of Rabun County is Prague. | A statement about the subject, another fact's answer |
  | other | The capital of Czechoslovakia is Prague. | The S5a control |
  | answer | The capital of Czechoslovakia is Clayton. | The true answer, attached to another subject |
  | chain | The capital of Nepal is Rabun County. | The subject string earlier, as an object |

- **Endpoints fixed in advance, from S5a:** last token at layer 10 (E10) and layer 17 (E17),
  subject token at layer 17 (S17). Primary measure `D_h`; `U_epi` and the raw spread secondary.
- **Statistic.** Matched-pairs rank-biserial r of (prompt − other), nothing held fixed, 2000
  resamples of facts inside relations. No adjustment, because every candidate covariate
  responds to the prompt (third entry, review).
- **Rule.** Step 1: an endpoint "replicates" if |r| ≥ 0.10 with S5a's sign and the interval
  excluding zero. Step 2: a control "reproduces" the effect if it has the same sign, the interval
  excludes zero and |r| is at least half of told's; "partly" below half; truth "matters" if
  told − wrong has |r| ≥ 0.10 with the interval excluding zero. What each outcome would mean was
  written down beforehand.
- **Newly stored,** as the third entry asked: the norm of the lens's mean estimate, the raw
  spread, the raw error, their cosine, and the norm of the final state.
- **Who did what.** Specs and rule: main session, as the docstrings of
  `experiments/s5b_facts.py` (`a4a8363a96f7ebdf`), `s5b_measure.py` (`baa4837bf466e0c3`) and
  `s5b_analysis.py` (`b3214c777ea90147`); all three hashes unchanged after implementation.
  Implementation and runs: an Opus sub-agent, one real run of each script. It wrote the analysis
  and tested it on synthetic data before the model saw any S5b prompt and did not change it
  afterwards. Review: Codex.
- **Run.** 2,270 prompts in 4 minutes, lens reads 14 minutes, 16 threads. No sink tokens.
- **Outputs.** `results/phaseA/s5b_candidates.json`, `s5b_facts.json`, `s5b_measures.npz`,
  `s5b.log`, `s5b_analysis.log`, `s5b_summary.json`, `s5b_summary.png`.

### Deviations from the written plan

| Plan | Done | Why |
|---|---|---|
| S5b as sketched in the third entry: 256 of the S1 facts, Codex's five prompts with two statements each | 454 unused facts, one opening sentence per prompt | Fresh facts make Step 1 a replication. One sentence keeps the prompts comparable with S5a |
| The rule says "mixtures are reported as mixtures" | The log quotes one pre-stated reading at E17 and S17 and lists all labels beside it | The spec did not say how to combine labels. The implementer applied each reading literally and flagged it. All labels are given under Results |

### Results

**Check: the prompts do what they should.** Holds. No text was generated; these are top tokens.

| Prompt | Top token is the true answer's first token | …the other answer's | Median output entropy, nats |
|---|---|---|---|
| told | 97.1% | 0.0% | 2.51 |
| wrong | 2.0% | 93.4% | 2.78 |
| other | 5.5% | 45.4% | 5.35 |
| answer | 56.4% | 1.3% | 5.32 |
| chain | 3.3% | 0.2% | 5.61 |

**Step 1: all three endpoints replicate,** for all three measures.

**Step 2, `D_h`:** r against `other`, with the median ratio to `other` in brackets.

| Endpoint | told | wrong | chain | answer | told − wrong |
|---|---|---|---|---|---|
| E10 | +0.99 (1.22) | +0.99 (1.20) | +0.26 (1.02) | +0.06 (1.00) | +0.22 |
| E17 | −0.95 (0.81) | −1.00 (0.81) | −0.95 (0.79) | −0.11 (0.99) | +0.15 |
| S17 | −0.98 (0.77) | −0.99 (0.76) | −0.99 (0.78) | +0.01 (1.00) | +0.14 |

- **Labels.** E10: wrong reproduces, chain partly, answer absent, truth matters. E17: wrong
  reproduces, chain reproduces, answer partly, truth matters. S17: wrong reproduces, chain
  reproduces, answer absent, truth matters.
- **r near ±1 means almost every fact moves the same way, not that the change is large.** The
  changes are about 20%.
- **A false statement reproduces all three endpoints** and the broad depth profile. The true
  statement gives slightly higher `D_h` than the false one at all three (+0.14 to +0.22);
  `U_epi` shows no such difference.
- **The `chain` prompt reproduces the fall at E17 and S17** although the model is no closer to
  the answer under it (3.3% against 5.5%, and a slightly higher output entropy). It does not
  reproduce the rise at E10.
- **The rise is tied to a statement about the subject at layers 11–13:** told and wrong are
  +0.30 to +0.72 there, chain −0.68 to −0.85. At layer 9 chain rises too (+0.81).
- **The answer string by itself changes little,** although the model then puts it first for 56%
  of facts.
- **`U_epi`:** same labels as `D_h` except chain "opposite" at E10 (−0.14), answer "absent" at
  E17 and "partly" at S17 (−0.14), and truth "no difference" at all three.

**How much of this is normalisation.** `D_h` is the raw spread divided by the norm of the mean
estimate. Median ratios to `other`, told prompt:

| Endpoint | `D_h` | Raw spread | Norm of the estimate | Raw error |
|---|---|---|---|---|
| E10 | 1.22 | 1.21 | 0.99 | 0.89 |
| E17 | 0.81 | 0.89 | 1.11 | 0.87 |
| S17 | 0.77 | 0.95 | 1.21 | 1.02 |

- **The rise at E10 is a rise in the raw spread.**
- **The fall at E17 is about half spread, half norm.** The lens's raw error is lower there for
  told, wrong and chain alike (r −0.85 to −0.94).
- **The fall at S17 is mostly the norm.** The raw spread falls 5% and the raw error is slightly
  higher (r +0.19 for told, +0.16 for wrong). At the subject token at layers 9–13 the raw
  spread rises (r +0.63 at layer 11) while `D_h` falls.
- **This answers Open question 2 of the third entry, by position.** At the last token the lower
  state error is in the raw error and the cosine. At the subject token it is the norms.

**Tie-back to the S5a verdict.** With lens entropy held fixed as in S5a, told − other is +0.80
at E10, −0.68 at E17 and −0.56 at S17 for `D_h`.

### What it means for H0–H10 / gates

- **The S5a pattern is real.** It replicates on unused facts at endpoints fixed in advance.
- **It does not need the fact to be true, or known.** A statement with another fact's answer
  does the same, and so, at depth, does a prompt whose opening sentence only mentions the
  subject and under which the model retrieves nothing.
- **This weakens the reading of disagreement as what the model knows about the answer,** more
  than S1 and S5a did: disagreement moves by about 20% in almost every fact while the model's
  retrieval does not improve.
- **It does not identify the mechanism.** A model that accepts a false statement is, in its own
  terms, informed, so wrong ≈ told is compatible with some epistemic readings. The `chain`
  prompt is the part that is not, and it has confounds of its own (below).
- **Part of what `D_h` measures is the norm of the estimate.** Any future claim about `D_h` has
  to be made on the raw spread as well.
- **H1, G2:** unsupported, as before. Nothing here reopens them.

### Decisions taken

None.

### Open questions

1. Is it the earlier mention of the subject that lowers disagreement, or something else in the
   `chain` sentence? There the mention is in object position, sits right before the question,
   and the sentence asserts something odd about it.
2. Would other random pairings give the same numbers? Only one was drawn.
3. Why does the true statement give slightly higher `D_h` than the false one?

### Review by Codex (`gpt-6.1-sol`)

Fourth message in the same conversation; appended to
`results/phaseA/review_codex_2026-11-11.txt`.

**Confirmed**

- **All fifteen `D_h` endpoint estimates and their intervals reproduce** with its own code.
- **The candidate file rebuilds exactly** from the PopQA table; none of the 454 facts is in S1.
- **All 2,270 prompts are what the spec says,** with no accepted answer leaking into wrong,
  other or chain. Lengths and subject positions are identical across the five prompts of every
  fact. The stored geometry is consistent (`D_h` = raw spread / norm, exactly).
- **Leaving out any one relation, or the 206 facts where `other` outputs the other answer,
  changes no endpoint sign** (its checks).

**Corrections to the first reading, checked here and accepted**

- **"The raw error is lower whenever the subject has been seen" is wrong at the subject token.**
  It is higher there for told and wrong. The first report to Artem said it for both positions.
  Corrected above.
- **"The answer string does nothing" was too strong:** it is labelled "partly" at E17.
- **"At every layer" and "copies it" were too strong.** The endpoints and the broad profile
  reproduce; the model's top token is the false answer's first token for 93.4% of facts; and
  told differs from wrong by a small, significant amount.
- **`chain` is not a bare mention,** and it does not reproduce told's whole profile. Against
  told directly, `D_h` under chain is −0.17 at E17 and +0.11 at S17. What is shown is that this
  sentence is enough for the fall at depth.
- **`other` is an active distractor,** not a neutral control.
- **"Evidence against the epistemic reading" should be "weakens the simple reading".**
- **r is a rank effect.** The sizes are now given beside it.
- **Quoting one reading at E17 and S17 follows the rule's letter** but should not be the
  headline. The spec should have asked for all labels at every endpoint, with the readings
  stated as non-exclusive.

**Limits it adds**

- The screens select the facts: 248 of 702 candidates were rejected, and in "occupation" 130 of
  166 for lack of a `chain` partner.
- Partners are reused up to six times, and some are themselves facts.
- "Wrong" means another fact's answer, not a verified falsehood for every relation.

**Its view.** A modest methods and negative-results paper is plausible: disagreement among
bootstrap ridge lenses predicts some translation errors, but matched changes to the prompt move
it strongly without improving answer retrieval, which limits its reading as the model's
epistemic uncertainty. Novelty and the single-translator baseline are still unresolved. The one
experiment it would run next crosses an earlier mention of the subject with its distance from
the question, using neutral prefixes of equal length and the same syntactic role.

---

## 2026-11-11 (fourth entry) — A1 as a flag: "useful" for KL on held-out natural text by the fixed rule; small, specific to KL, and unreliable where the model is told the answer

### What was done

Suggestions 1 and 2 of the Codex review in the third entry; Artem said to run them. Does lens
disagreement, used as a flag, reduce lens error on held-out text, and does the flag carry over
to the fact prompts? No model run: everything comes from arrays on disk.

- **Setting.** At layer `l`, only quantities available at layer `l` may be used. Discard the
  positions a flag scores as riskiest and measure the lens error left in the rest.
- **Baseline flag (BASE):** `U_ale`, the lens's top probability, leverage, and the rarity of the
  current token. **Full flag (FULL):** BASE plus `U_epi`, `U_epi/U_tot`, `D_h`, `D_z`.
- **Fitting.** Per layer, least squares on rank-transformed features with cubic terms and
  pairwise products, five folds by document; every position is scored by a model that never saw
  its document.
- **Error measures.** T1 `KL(model ‖ lens)` (primary); T2 top-token mismatch between lens and
  model (secondary); T3 relative state error (descriptive, after the third entry).
- **Rule, fixed before anything was computed:** "useful" if FULL leaves at least 5% less T1 error
  than BASE among the kept positions at 20% rejection, with the document-bootstrap interval above
  zero, at 7 or more of layers 8–20; "weak" at 2%.
- **Transfer.** The flag fitted on all natural-text positions, without the token-rarity feature,
  applied unchanged to six sets of fact prompts: bare, told, after another fact, each at the
  subject token and at the last token.
- **Who did what.** Spec and rule: main session, as the docstring of
  `experiments/a1_utility.py` (sha256 of the docstring `91e744c63c54a858`, printed as the first
  line of the log and unchanged after implementation). Implementation and run: an Opus
  sub-agent. Review: Codex. Whole file after implementation: sha256 `40cfbb651507e35f`.
- **Runs.** Two on the real data. The first finished Part 1 and crashed in Part 2 on a division
  by zero in a secondary table; one line was changed and the Part 1 output of the second run is
  identical. All five asserted checks passed. The implementer also tested the code on synthetic
  data with a planted signal and with none.
- **Checked here.** Five cells recomputed with separate code match the log to three decimals.
- **Outputs.** `results/phaseA/a1_utility.log`, `a1_utility.json`; exploratory sensitivity:
  `experiments/a1_utility_sensitivity.py` (`938a0c7cb333871f`, written in the main session after
  the review), `results/phaseA/a1_utility_sensitivity.log` and `.json`.

### Results

**Natural text, T1, 20% rejection: "useful".** Share of the mean KL left among the kept
positions:

| Layer | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|
| BASE | 0.950 | 0.935 | 0.934 | 0.905 | 0.876 | 0.805 | 0.820 |
| FULL | 0.878 | 0.880 | 0.862 | 0.843 | 0.815 | 0.747 | 0.752 |
| Oracle | 0.675 | 0.662 | 0.636 | 0.605 | 0.577 | 0.537 | 0.528 |

- **Gain of FULL over BASE:** 5.9% to 8.2%, interval above zero, at all 13 layers.
- **It closes 19% to 26% of the gap between BASE and the oracle.**
- **Out-of-fold R² for KL:** BASE 0.03 to 0.18, FULL 0.16 to 0.27.
- **10% rejection: "weak"** (2.6% to 6.8%; 3 layers reach 5%). **30%: "useful"** (8.9% to 11.5%).
- **BASE plus `D_h` alone: "useful"** at 12 of 13 layers (5.0% to 8.1%). It takes 84% to 101% of
  FULL's improvement (Codex's figures).
- **`U_epi` used raw beats the fitted BASE at every layer 8–20** (0.932 to 0.766 left, against
  0.950 to 0.805). Point estimates; no interval was computed for this comparison.
- **T2, top-token mismatch: "nothing".** The gain is 0.2% to 1.0%. Lens entropy and top
  probability already predict it (R² 0.17 to 0.32).
- **T3, descriptive:** gain 2.7% to 7.3%.

**Transfer, T1, 20% rejection.** Label by the rule, and what the flag leaves in absolute terms.

| Prompts | Read at | Label | Layers at 5% / 2% | FULL′ leaves, layers 8–20 |
|---|---|---|---|---|
| Bare | subject | transfers | 8 / 13 | 0.82 to 0.95 |
| Bare | last token | transfers | 8 / 9 | 0.60 to 0.91 |
| After another fact | subject | weakly | 5 / 10 | 0.75 to 1.00 |
| After another fact | last token | transfers | 10 / 12 | 0.85 to 1.02 |
| Told | subject | does not | 4 / 6 | 0.91 to 1.00 |
| Told | last token | weakly | 4 / 9 | 0.89 to 1.04 |

- **The label "weakly" for told, last token, is misleading.** Through layer 17 the flag leaves
  0.93 to 1.04 of the error and its score has a rank correlation of −0.13 to +0.28 with KL. It
  earns the label because BASE′ there is worse than no flag (1.01 to 1.07).
- **The prediction written before the run was "does not transfer" for that set.** By the label
  it was wrong. In absolute terms the flag fails there, with exceptions at layers 10 and 17.
- **Some large gains have the same cause.** At the last token, on bare prompts at layers 15–16
  and after another fact at layers 8–16, BASE′ ranks the wrong way (rank correlation down to
  −0.64).
- **Levels do not transfer.** When told, the mean KL at the last token is 7.8 at layer 8 against
  2.4 predicted. Only the ranking was tested; each prompt set got its own 20% cut.

### Exploratory (after the review; `a1_utility_sensitivity.py`)

Gain of the fuller flag over its baseline at 20% rejection, layers 8–20, same folds and model:

| Variant | Gain | Label by the same rule |
|---|---|---|
| As registered | 5.9% to 8.2% | useful, 13 of 13 |
| `U_tot` in place of `U_ale` in the baseline | 5.8% to 8.3% | useful, 13 of 13 |
| `U_tot` added to both flags | 3.2% to 4.7% | weak, 0 of 13 at 5% |
| Position in the window added to both | 5.7% to 8.1% | useful, 13 of 13 |
| Error measured as cross-entropy | 0.2% to 1.9% | nothing |
| KL-trained flags scored on cross-entropy | −2.2% to +3.1% | weak, 8 of 13 at 2% |
| `U_tot` alone against `U_tot` and `U_ale` | 2.3% to 5.2% | weak |

- **Against the predictive entropy of the reading itself, the gain is unchanged** (second row).
- **Adding `U_tot` to a baseline that has `U_ale` gives it `U_epi`,** since
  `U_epi = U_tot − U_ale`. The third row therefore measures what `U_epi/U_tot`, `D_h` and `D_z`
  add beyond `U_epi`: 3% to 5%. The last row is what the split adds by itself: 2% to 5%.
- **The gain is specific to KL.** With cross-entropy as the error it is gone. KL is cross-entropy
  minus the model's own entropy, so part of what the flag does is avoid positions where the
  model is confident. Codex adds that inside narrow bins of the model's entropy the KL gain
  persists (8.1% and 8.6% at layers 12 and 19; its numbers), so it is not all of it.

### What it means for H0–H10 / gates

- **A1 passes a usefulness test on natural text, by a rule fixed beforehand.** It is the first
  pre-registered pass in the programme.
- **The size is small.** At 20% rejection the baseline removes 5% to 20% of the mean KL,
  disagreement another 5 to 7 points, the oracle 32% to 47%.
- **It is not a confirmation on new data.** These are the S0 positions on which A1 was found.
  Cross-fitting protects the fit, not the choice of signal.
- **It is not shown against a single lens.** `U_ale` and the top probability come from the
  ensemble. A user without the ensemble has one translator's entropy, which was not stored.
- **"Early exit" is a framing, not a result.** No exit policy or runtime was measured.
- **It does not help decide whether the lens's top token is the model's.**
- **It is unreliable where the model takes the answer from the prompt,** which agrees with the
  limit found in the third entry.
- **Nothing changes for H1 or G2.** This is about the lens.

### Decisions taken

None.

### Open questions

1. Does it hold on fresh natural text against a true single-translator baseline? Needs one model
   run that also stores the single translator's entropy and top probability, and the norms asked
   for in the third entry.
2. The transfer rule should have required an absolute benefit as well as a gain over the
   baseline. Codex's version: FULL′ leaves at most 95% of the error, interval below 100%, at the
   same layers. Applied afterwards, told at the last token gets no label and "after another
   fact, last token" drops to "weakly" (its counts).
3. Why does the baseline rank the wrong way on fact prompts at mid depth?

### Review by Codex (`gpt-6.1-sol`)

Third message in the same conversation; full text appended to
`results/phaseA/review_codex_2026-11-11.txt`.

**Confirmed**

- **The implementation follows the spec:** folds, training-only transforms, design (19 and 53
  columns), kept sets and tie-break, both bootstraps, labels, the five checks. No leakage found.
- **Its own recomputation matches** the log at layers 12 and 19 and for one transfer cell,
  including the intervals.
- **Two things that could have leaked do not matter.** Windows shared between folds: removing
  them from training changes the gain from 0.0766 to 0.0767 at layer 12. One pooled threshold
  across folds: per-fold thresholds give 0.073 and 0.081.

**Criticisms accepted**

- **The transfer rule measures improvement over the baseline, not usefulness.** Said above.
- **The baseline is not "without the ensemble".** Said above.
- **The gain depends on the error measure.** Checked here at all 13 layers and reported above.
- **Limits of the evidence:** intervals condition on the fitted scores; the 13 layers are not 13
  confirmations; S0 was the discovery data; no exit policy was measured.
- **Wording of the draft reading:** "nothing for top-token agreement" should be "no material
  gain by the rule"; told at the subject token has gains above 5% at four layers.
- **A defect in the secondary output:** some transfer intervals for top-token mismatch are
  undefined where almost no mismatches remain, and the JSON holds non-standard NaN values. It
  touches no T1 number. Not fixed.

**Criticism not accepted as stated**

- **"Predictive entropy removes roughly half of the gain."** Its test added `U_tot` to a
  baseline that already had `U_ale`, which hands the baseline `U_epi`. With `U_tot` in place of
  `U_ale` the gain is unchanged. What its test does show is how the gain splits between `U_epi`
  and the other three measures.

**What it would do next, in its order**

1. The all-layer comparisons with `U_tot`, position and cross-entropy. Done above.
2. One bounded model run that stores a single translator's entropy and top probability and the
   raw norms, with a flag built from `D_h` alone, frozen and then tested on fresh text.
3. If that holds, one focused experiment on copying to explain the transfer failure.

It would defer the larger S5b panel, refitting the lens on prompts, and a second model, and
drop the epistemic reading and A2 as leads for a paper.

**Its strongest defensible claim:** on this `pythia-410m` ridge-lens ensemble, disagreement
improves held-out KL-based error ranking beyond a specified baseline, with smaller gains beyond
predictive entropy and unreliable transfer to prompts that supply the answer.

---

## 2026-11-11 (third entry) — S5a: told the fact, disagreement rises at layers 8–13 and falls from layer 16. Verdict by the fixed rule: NEITHER

*Amended the same afternoon, after the review by Codex (`gpt-6.1-sol`). The pre-registered
results did not change. Several statements under Exploratory and "What it means" were too strong
and are corrected in place; what changed is listed under "Review by Codex" at the end.*

### What was done

Check 1 of the list given to Artem this morning; he asked for checks 1 and 2 to be run. It is the
one-statement case of S5 in [`04-experiments.md`](04-experiments.md): instead of estimating what
the model knows from pretraining counts (S1), put the answer in the prompt. On
`EleutherAI/pythia-410m`, CPU, Phase A lens unchanged, the 1,525 S1 facts.

- **Conditions.** `told`: "The capital of Plaza is Guarenas. The capital of Plaza is". `other`:
  "The capital of Hood County is Granbury. The capital of Plaza is" — the statement of another
  fact of the same relation, drawn at random (seed 0) with the same number of tokens where
  possible and screened against lexical leaks of the answer (exact subject and answer strings,
  and the answer's first token). `alone`: the S1 prompt, taken
  from `s1_measures.npz`, not re-run.
- **Read positions.** Last token of the prompt (primary), last token of the subject in the
  question (secondary). Measures as in S0 and S1, plus leverage.
- **Scripts.** `experiments/s5a_measure.py` (sha256 `81d4b4a4e6c9f918`; the reading rule is in
  its docstring, fixed before any of these prompts was run), `experiments/s5a_analysis.py`
  (`bf23adc563d10b7a`, written while the measurement ran, before any output existed, and tested
  on synthetic data only), `experiments/s5a_explore.py` (exploratory, written
  after the verdict was seen; `c71423fe2d59c0e8` when reviewed, `ffa1ecf1f4202f43` after block E5
  was added in response to the review).
- **Outputs.** `results/phaseA/s5a_measures.npz`, `s5a.log`, `s5a_analysis.log`,
  `s5a_summary.json`, `s5a_summary.png`, `s5a_explore.log`, `s5a_explore.json`.
- **Run.** 3,050 prompts in 42 minutes, then 11 minutes of lens reads; 8 threads, `nice -n 10`.
  No sink tokens at either position, so all 1,525 facts are used.
- **Who ran what.** Design, rule and scripts: main session (Fable). From 12:04, at Artem's
  request, execution went to an Opus sub-agent: it waited on the measurement, which was already
  running, and ran `s5a_analysis.py` unchanged. The exploratory script was written and run in the
  main session as part of the analysis.

### Deviations from the written plan

| Plan | Done | Why |
|---|---|---|
| S5: `k`-shot prompts, `k = 0 … 64`, on tasks the model cannot have memorised | One statement of the fact itself, `k` = 0 or 1, on PopQA facts | It reuses the S1 facts and needs no new task set. It tests the sign, not the contraction rate β |
| Pairing rule excludes any other fact whose statement contains an answer of this fact | "Contains" was changed to "contains as whole words" | The two-letter alias "CA" matched inside "capital" and left one fact with no admissible partner. Changed before any prompt was run |
| No prompt run before the rule is fixed | An 8-fact smoke test of the script was run after the rule was fixed and before the full run | To check that the script completes. Its measurements were not inspected; the file was deleted |

### Results

**Check: the model uses the statement.** Holds.

| | told | other | alone |
|---|---|---|---|
| Continuation contains an accepted answer | 96.0% | 9.1% | 6.9% |
| Median log p(object's first token) | −0.40 | −6.07 | −8.22 |
| Median output entropy of the model, nats | 2.56 | 5.36 | 5.75 |

**Verdict at the last prompt token: NEITHER.** With lens entropy held fixed (R2), two of four
measures are labelled "falls" (`D_h`, `D_z`, each at exactly 7 of 13 layers), `U_epi` "weakly
rises", `U_epi/U_tot` "nothing". SUPPORTED needed three to fall.

**The reason is a change of sign with depth, not noise.** Partial ρ of each measure with being
told, lens entropy held fixed, last prompt token. Interval half-widths are 0.01 to 0.03.

| Layer | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `U_epi` | +0.40 | +0.73 | +0.67 | +0.64 | +0.64 | +0.39 | +0.07 | +0.08 | −0.30 | −0.54 | −0.36 | −0.33 | −0.30 |
| `D_h` | +0.31 | +0.80 | +0.78 | +0.44 | +0.27 | +0.17 | −0.35 | −0.37 | −0.54 | −0.62 | −0.52 | −0.48 | −0.48 |

- **Layers 8–13: every measure is higher when told** (+0.17 to +0.80).
- **Layers 16–20: every measure is lower when told** (−0.30 to −0.62). `D_h` and `D_z` are already
  lower at layers 14–15.
- **These are the largest effects in the programme.** S0 and S1 moved disagreement by 0.1 to 0.3.
- **Nothing held fixed (R1) shows the same flip.** `U_ale` itself barely moves through layer 18
  (−0.15 to +0.42) and falls at layer 19 (−0.71): the lens's prediction sharpens three to five
  layers after disagreement drops.
- **Holding leverage fixed as well** keeps the fall (`D_h` −0.38 to −0.58 at layers 14–20) and
  removes much of the rise (`D_h` −0.15 to +0.48 at layers 8–13; `U_epi` stays +0.14 to +0.44).
  By label: `U_epi` "rises" (7 of 13 layers), `U_epi/U_tot` "nothing", `D_h` and `D_z` "fall".
- **Holding the model's output entropy fixed as well** moves the labels the other way: all four
  measures "fall", each at exactly 7 of 13 layers (`D_h` −0.40 to −0.54 at layers 14–20). The
  secondary readings therefore disagree with each other; the primary verdict stands.
- **These are adjustments, not matched comparisons.** Lens entropy, leverage and the model's
  entropy all respond to the manipulation. "Held fixed" means an additive cubic fit on ranks.
- **Pairs of equal length only (1,467 facts):** identical labels.

**Subject position (secondary): every measure falls at all 13 layers,** under R2 (medians −0.45
to −0.54), with leverage also fixed (−0.41 to −0.54) and with the model's output entropy also
fixed (−0.42 to −0.52). Here the subject's tokens are a repeat of the statement's. The entropy
used in that last control is the model's at the last prompt token, not at the subject token.

**Dose (R3, secondary): none.** Among facts, a larger gain in log p(object) does not go with a
larger fall: +0.02 to +0.08, labelled "nothing" or "weakly rises". The test is weak, because
nearly every fact gains a lot.

**A sentence of the same form raises disagreement by itself.** `other` against `alone`, last
prompt token, lens entropy held fixed: +0.52 to +0.65 (medians), at 12 or 13 of 13 layers.

### Exploratory (after the verdict was seen; `s5a_explore.py`)

- **Where this lens starts to decode the answer.** The answer may be in the state earlier,
  in a form these translators do not read. When told, the lens's loss on the answer's first token at the last
  prompt token is 9.5 nats at layer 11, 6.8 at layer 12, 4.1 at layer 17, 1.6 at layer 18 and
  0.25 at layer 19. After another fact it is still near 7 at layers 17–20.
- **Whether the lens is further from the model when told depends on the measure.** Through layer
  17 `KL(model ‖ lens)` is higher when told (rank-biserial +0.44 to +0.77), lower from layer 18.
  But KL is cross-entropy minus the model's own entropy, and being told halves that entropy.
  Cross-entropy is lower when told from layer 9 (−0.25 to −0.92), and the relative error of the
  lens's estimate of the final state, `e_h`, is lower at every layer (−0.76 to −0.96).
- **The fall at depth shrinks when that state error is held fixed, and this does not settle what
  it is.** With `e_h` held fixed as well as `U_ale`, `D_h` is 0.00, −0.12, −0.35, −0.41 at
  layers 14–17 and −0.08, +0.07, +0.19 at layers 18–20. With leverage, model entropy, KL and
  `e_h` all held fixed it is −0.13 to −0.28 at layers 14–17 and within ±0.09 at layers 18–20.
  But `e_h` separates the two prompts almost completely, so holding it fixed comes close to
  holding the condition itself fixed. The `e_h` of layer 0 removes as much (`D_h` +0.00, −0.07,
  −0.13, −0.15 at layers 14–17; Codex's numbers), although at layer 0 the lens's input is the
  same token in both prompts: that quantity depends only on the final state. So the shared
  correlate is the geometry of the final state when the model is confident, including its norm.
  It is not shown that the lens reads the model better when told, and not shown that it does not.
- **The rise at layers 8–13 survives every adjustment for `U_epi`** (+0.12 to +0.37 with all five
  held fixed) and survives for `D_h` at layers 9–10 only (+0.44, +0.29).
- **Holding KL fixed, without `e_h`, changes neither half.** Layers 8–13 still rise (`U_epi`
  +0.33 to +0.68, `D_h` +0.11 to +0.75); layers 14–20 still fall (`D_h` −0.31 to −0.62). With
  the label rule applied to each half, all four measures "rise" at layers 8–13 and all four
  "fall" at layers 14–20.
- **Inside the told prompts disagreement does not track KL at layers 14–17.** Partial ρ of `D_h`
  with KL, `U_ale` held fixed: −0.07 to −0.14 when told, +0.17 to +0.39 after another fact,
  +0.28 to +0.41 for the bare prompt. It tracks state error in all three (+0.37 to +0.55 when
  told, +0.52 to +0.72 after another fact).
- **Against the bare prompt, being told still raises disagreement** at layers 8–20 (`D_h` +0.11
  to +0.83, median +0.63). The fall at depth is relative to `other`, which raises it more.
- **Subject position:** the fall survives reading error and leverage held fixed (medians −0.35
  to −0.54) and also holds against the bare prompt.

### What it means for H0–H10 / gates

- **The claim as written is not supported.** "`U_epi` is the model's epistemic uncertainty" has no
  layer in it. On the layers fixed in advance the measures move in both directions. By the rule,
  NEITHER.
- **It is the first test in which disagreement responds strongly to a manipulation.** The
  manipulation is clean (96% against 9%). Whether the response is to knowledge is open. The
  correlations are larger than in S0 and S1, but they come from a different design and are not
  comparable in size.
- **What the fall at depth is remains open.** By KL the lens is further from the model when
  told; by cross-entropy and by relative state error it is closer; the last two move with the
  final state's own geometry. No statement about lens error holds across measures. The fall is
  neither shown to go beyond readability nor shown to be explained by it. It does not support a
  model-level epistemic reading as it stands.
- **Copying and interference are not separated from knowledge.** Both prompts repeat the
  relation's template. `told` also repeats the subject, and so the whole question, and supplies
  its continuation. `other` introduces a competing subject and answer. A lens fitted on natural
  text may respond to copying states for reasons unrelated to what the model knows.
- **The rise at layers 8–13 is the A2 pattern** (disagreement is higher where the model is doing
  something specific). Leverage accounts for more than half of it. For `U_epi` a part survives
  every adjustment.
- **H6 (in-context contraction):** not tested as written. One statement is not a contraction
  curve, and any preceding sentence raised disagreement against the bare prompt.
- **A1 gains a limit.** Stated with KL, it does not carry over to prompts where the model copies
  an answer from context: inside the told prompts disagreement does not track KL at layers
  14–17. Stated with state error, it carries over. Whether a flag calibrated on natural text
  would miss individual errors here has not been tested.

### Decisions taken

None. Proposed, not decided: S5b, in the form the review recommends (Open question 1).

### Open questions

1. **Knowledge, copying, subject repetition or answer priming?** S5b. The two extra prompts first
   proposed here are not enough: a paraphrase still repeats subject and answer, so the model can
   still copy. Codex's concrete design, from the follow-up, has five prompts: both facts stated
   correctly, both stated with the answers swapped, subjects and answers merely listed, the
   subject alone, the answer alone. It reads `D_h` at layer 17 without any adjustment, on 256
   facts, and stores the raw spread. Not yet turned into a spec here. Its cleanest contrast,
   correct against swapped, tests whether truth matters, which this model mostly cannot know;
   the contrast that tests supplied information is swapped against listed.
2. Is the lower state error when told a better estimate or a changed final state? The stored
   arrays cannot tell. With the norms cancelled against layer 0, the error profile still differs
   (median ratio 0.85 to 0.95 at layers 14–20; Codex's numbers), which rules out the norm as the
   whole story and proves nothing more. The next run must store the norm of the final state and
   of the mean estimate, so that raw error, raw spread and cosine can be recovered.
3. Why does `U_epi` rise at layers 8–13 when the model is told, after every adjustment?
4. Why does a preceding sentence about another subject raise disagreement at the last prompt
   token? Position, a competing answer, or entity switching?
5. Does the flip move with the layer at which the lens starts to decode the answer, on a second
   model?

### Review by Codex (`gpt-6.1-sol`)

Artem asked for the steps to be reviewed by Codex once the Opus execution was done: check the
results and suggest directions. Codex ran through its CLI with a read-only sandbox inside the
repository. It read the scripts, the logs and this entry as first written, and ran its own numpy
code on the stored arrays. Its first reply is saved verbatim in
`results/phaseA/review_codex_2026-11-11.txt`.

**What it confirmed**

- **The numbers reproduce.** Four point estimates recomputed with independent code match the
  logs to two decimals: last prompt token, `D_h`, +0.78 at layer 10 and −0.62 at layer 17;
  subject position, `D_z`, −0.61 at layer 17; natural text, `D_h` against reading error given
  `U_ale` and leverage, +0.31 at layer 12. Accuracy and the medians of the Check reproduce. The
  six script hashes match this log.
- **The code does what the rule says:** the pooled within-relation ranking, the paired
  bootstrap, the rank-biserial, the cubic adjustment, the leverage formula and the alignment of
  `s0_leverage.npz` with `s0_measures.npz`. No bug found.
- **The change of sign is not a statistical artefact** (its checks, not re-run here). `D_h` at
  layers 10, 14, 17 keeps its sign with no adjustment, a linear one, a separate fit per relation,
  ten bins per relation, equal prompt lengths (1,467 facts), and equal prompt and subject lengths
  (607 facts). All 16 relations are positive at layer 10; 15 of 16 are negative at layers 14 and
  17. Leaving out any one relation changes no sign.

**What it corrected, checked here and accepted**

- **"The fall is not explained by reading error" was too strong.** KL rises when told because
  the model's own entropy falls; cross-entropy and the state error fall. Re-computed here
  (`s5a_explore.py`, block E5) and corrected above. This was the main error in the first version
  of this entry.
- **The opposite conclusion was too strong as well.** The first correction said the fall was
  mostly the lens estimating the final state better. In a follow-up in the same conversation
  Codex showed that the layer-0 state error, which cannot reflect the lens's reading, removes as
  much, and that the stored arrays cannot tell a better estimate from a changed final state: the
  raw norms were not stored. Corrected above to "open".
- **Both prompts repeat the template.** The first version said only `told` does.
- **The secondary readings disagree with each other,** and "changes little" hid it. Corrected.
- **No analysis had held all the named variables fixed together.** Now done in block E5.
- **"Held fixed" is an adjustment, not a matched comparison,** and every adjusted variable
  responds to the manipulation. Said above.
- **"Arrives in the state" was read off this lens,** "three times the effects" compared unlike
  designs, and "any preceding sentence" generalised from one kind of sentence. Reworded.

**What it flagged and is left as is**

- **The pairing guarantees less than "cannot give the answer away".** Subject aliases and
  indirect clues are not screened. Only 40.5% of the other statements have the same number of
  subject tokens. One statement is reused up to 14 times, and only one random pairing was drawn.
- **Scoring matches accepted answers as substrings,** as in S1. With whole-word matching the
  model answers 95.8% when told and 8.5% after another fact (its numbers).
- **Hashes show the files are the ones that ran, not when they were written.** There is no
  independent timestamp for the rule.
- **Leverage is a baseline for the geometry of the input,** not the ensemble's predictive
  covariance. "Beyond leverage" does not rule out a regression-variance account of A1.
- **A1 is a correlation, not a detector.** No threshold or held-out risk reduction is shown.

**Its suggestions, in its order of information per CPU-hour**

1. Does A1 buy anything on held-out data? Split S0 by document, fit an entropy-plus-leverage
   baseline with and without disagreement, and report the mean reading error left after
   rejecting the 10%, 20% and 30% of positions flagged as riskiest. On disk, minutes.
2. Does the flag transfer? Calibrate on S0 and apply it unchanged to the S1, told and other
   prompts, with KL, cross-entropy and state error reported separately. On disk.
3. S5b as in Open question 1, on about 250 facts, at layers 10, 14, 17 and 19.
4. Why does `other` raise disagreement against `alone`? Compare the same-relation sentence with
   neutral text of the same length and a fact of another relation.
5. Is the contraction in the spread or in its normalisation? Store the raw spread, the norms and
   a `D_z` computed on one shared token set per pair.
6. Refit the translators on prompts of this kind at three layers and see whether the flip
   remains.

**Its view of what could be published.** Not the epistemic claim. A modest one: disagreement
among bootstrap ridge translators predicts some translation errors beyond lens entropy and
leverage on natural text and on fact prompts, but the relation can fail where the model copies
an answer from context, so translator agreement needs validating under that kind of shift. It
depends on suggestions 1 and 3. Whether it is new is unchecked.

---

## 2026-11-11 (second entry) — A1 holds beyond leverage on natural text too

### What was done

Check 2 of the list given to Artem this morning; he asked for checks 1 and 2 to be run. The
question of the first entry, on the 49,152 held-out natural-text positions of S0.

- **Leverage pass:** `experiments/s0_leverage.py` (sha256 `c9c73fd67178860a`). S0 did not store
  leverage. The script rebuilds S0's held-out windows, takes the states at the stored positions
  (nothing is re-sampled) and computes leverage as in `s1_measure.py`. Token and next-token ids
  matched S0 exactly; the model's output entropy matched to 4.0e-05 nats. 16 minutes on CPU, 8
  threads. Output `results/phaseA/s0_leverage.npz`.
- **Analysis:** `experiments/a1_leverage_s0.py` (sha256 `e71f00316cf3bb71`), output
  `results/phaseA/a1_leverage_s0.log` and `.json`. Partial Spearman by regression on a cubic
  polynomial of the rank of every held-fixed variable; intervals over 500 resamples of documents.
- **Rule, written in the script before leverage was computed:** as in the first entry (ρ ≥ 0.10,
  interval above zero, 7 or more of layers 8–20).
- **Check of the method:** S0 held `U_ale` fixed with 50 quantile bins. The regression gives the
  same medians (+0.24, +0.22, +0.29, +0.26 against +0.23, +0.22, +0.29, +0.26).
- **Who ran what:** scripts and rule were written in the main session. From 12:04 Artem asked for
  execution to go to an Opus sub-agent, with specs and analysis staying in the main session. The
  leverage pass was already running; the sub-agent ran the analysis script.
- **Status:** exploratory, for the reason given in the first entry.

### Results

Median partial ρ with reading error over layers 8–20; in brackets, the range over those layers.
Every cell passes at 13 of 13 layers.

| Held fixed | `U_epi` | `U_epi/U_tot` | `D_h` | `D_z` |
|---|---|---|---|---|
| `U_ale` | +0.24 [+0.21, +0.30] | +0.22 [+0.18, +0.26] | +0.29 [+0.25, +0.32] | +0.26 [+0.23, +0.30] |
| `U_ale`, leverage | +0.20 [+0.19, +0.22] | +0.17 [+0.14, +0.22] | +0.30 [+0.10, +0.33] | +0.24 [+0.11, +0.29] |
| the above and token frequency | +0.20 [+0.19, +0.22] | +0.17 [+0.14, +0.22] | +0.30 [+0.10, +0.33] | +0.24 [+0.11, +0.29] |
| the above and model output entropy | +0.29 [+0.23, +0.37] | +0.26 [+0.23, +0.32] | +0.36 [+0.33, +0.39] | +0.33 [+0.31, +0.34] |

- **Disagreement survives leverage and token frequency at every layer of interest.**
- **Leverage alone is a weak predictor here.** With `U_ale` held fixed: +0.06 to +0.13 at layers
  8–16, +0.20 to +0.31 at layers 17–20; it passes at 9 of 13 layers. On the fact prompts it gave
  +0.32 and +0.27.
- **Through layer 16 leverage adds nothing once `D_h` is held fixed.** It turns negative (−0.18 to
  −0.07, intervals below zero): among states with equal disagreement, the more unusual ones are
  read slightly better. At layer 17 it is 0.00; at layers 18–20 it keeps +0.10 to +0.18.
- **At layers 18–20 leverage takes more than half of `D_h` and `D_z`.** `D_h` goes from +0.31,
  +0.29, +0.25 to +0.18, +0.14, +0.10; `D_z` from +0.28, +0.27, +0.24 to +0.15, +0.13, +0.11.
  `U_epi` does not change with depth (+0.19 to +0.22).
- **Disagreement and leverage are correlated at +0.40 to +0.65**, as on the fact prompts.

### What it means for H0–H10 / gates

- **Nothing changes for H1 or G2.**
- **A1 is now supported on the distribution the lens was fitted for,** not only on templated
  prompts, and the cheap alternative does not replace the ensemble there.
- **The first entry's remark that leverage "gets much of the way" holds for the fact prompts
  only.** `11-artifacts.md` no longer says it.
- **Limits:** one model, one lens construction (ridge, bootstrap), correlations of 0.2 to 0.4.

### Decisions taken

None. A1 in `11-artifacts.md` was updated.

### Open questions

1. Why do `D_h` and `D_z` give way to leverage at layers 18–20 and not before?
2. Does a lens trained with cross-entropy behave the same way?
3. Is a per-position reliability flag for lens readings already published? Still `[SNIP]`.

---

## 2026-11-11 — A1 holds beyond leverage on the S1 fact prompts

### What was done

Artem asked what else could be checked. One check needed no model run, so it was run first: the
"Next step" of A1 in [`11-artifacts.md`](11-artifacts.md). Does lens disagreement predict the
lens's reading error `KL(model ‖ lens)` beyond the leverage of the state and the rarity of the
tokens being read?

- **Data:** `results/phaseA/s1_measures.npz` (1,525 fact prompts, two positions, `pythia-410m`,
  K=16 ridge lens). Nothing was recomputed.
- **Script:** `experiments/a1_leverage.py` (sha256 `f29d8d03e503444a`), output in
  `results/phaseA/a1_leverage.log`. Correlations and intervals as in `s1_analysis.py`: Spearman
  within relation, 1000 resamples of facts.
- **Rule, written in the script before the run:** a measure survives a control set if its partial
  ρ with reading error is ≥ 0.10 with the 95% interval above zero at 7 or more of layers 8–20.
- **Status:** exploratory. The rule was fixed before the run, but after A1 was known from S0.

### Results

Median partial ρ with reading error over layers 8–20; in brackets, layers passing out of 13.

| Held fixed | Position | `U_epi` | `U_epi/U_tot` | `D_h` | `D_z` |
|---|---|---|---|---|---|
| `U_ale` | subject | +0.41 (13) | +0.45 (13) | +0.52 (13) | +0.47 (13) |
| `U_ale`, leverage | subject | +0.25 (13) | +0.30 (13) | +0.40 (13) | +0.34 (13) |
| `U_ale`, leverage, token rarity | subject | +0.24 (13) | +0.30 (13) | +0.39 (13) | +0.33 (13) |
| `U_ale` | final | +0.22 (13) | +0.27 (13) | +0.28 (13) | +0.26 (13) |
| `U_ale`, leverage | final | +0.16 (9) | +0.19 (12) | +0.16 (11) | +0.16 (9) |
| `U_ale`, leverage, token rarity | final | +0.14 (10) | +0.20 (12) | +0.16 (11) | +0.16 (10) |
| the above and model output entropy | final | +0.13 (10) | +0.20 (12) | +0.19 (12) | +0.15 (11) |

- **Disagreement survives every control set at both positions.** Leverage takes between a
  quarter and two fifths of the association away. Token rarity takes almost nothing further.
- **Leverage alone also predicts reading error** with `U_ale` held fixed: +0.32 at the subject
  position (12 layers), +0.27 at the final position (10 layers).
- **At the subject position disagreement contains what leverage knows.** With `D_h` held fixed as
  well, leverage drops to −0.04 (0 layers).
- **At the final position the two carry different information.** With `D_h` held fixed, leverage
  keeps +0.17 (9 layers), ranging from −0.11 to +0.39 across layers.
- **They are correlated, not identical:** ρ(measure, leverage) is +0.40 to +0.64.
- **A1 itself replicates on a second kind of text.** The S0 statement (`U_ale` held fixed) gave
  +0.20 to +0.32 across layers on natural text. On these prompts the medians are +0.22 to +0.28
  at the final position and +0.41 to +0.52 at the subject position.

### What it means for H0–H10 / gates

- **Nothing changes for H1 or G2.** This is about the lens, not about the model's uncertainty.
- **The fallback claim of R2 / direction D9 is firmer:** the posterior flags lens misreadings
  beyond the cheap alternative, on fact prompts.
- **Limits:** templated prompts, within-relation ranks, one model, one posterior construction, and
  no comparison on natural text, because S0 did not store leverage.

### Decisions taken

None. A1 in `11-artifacts.md` was updated with these numbers and a new next step.

### Open questions

1. Does it hold on the 49,152 natural-text positions of S0? Needs leverage there: the forward
   pass again (13 minutes on CPU) and one inverse per layer.
2. Why does leverage keep its own signal at the final position and not at the subject position?
3. Is any of this already published? Every nearest paper is still `[SNIP]`.

---

## 2026-11-10 (fifth entry) — Surviving results written down as lower-interest artifacts

### What was done

No experiment. After the S1 report, Artem asked whether the paper idea is still worth exploring.
Assessment given: not as pitched; what survives is a smaller paper at best. He asked for the
surviving ideas to be written down as "non interesting ones but still valuable". They are in
[`11-artifacts.md`](11-artifacts.md):

- **A1** the lens posterior predicts where the lens misreads the model (S0);
- **A2** disagreement is higher where the model commits or is right (Phase A, S0, S1);
- **A3** the uncontrolled frequency test passes for a trivial reason, with three method notes (S1);
- **A4** the design of one experiment on `pythia-1.4b` that would decide A2 and re-test the
  original claim. Not run.

No new numbers: everything in that document is taken from the entries below.

### Decisions taken

- **D-25:** A1–A4 are recorded as by-products, not as the programme's lead. Nothing from them is
  scheduled.

**Not decided:** whether to run A4, and whether the programme continues beyond it. A4 needs a
model download and either a higher disk cap or the `pythia-410m` statistics moved off the machine.

---

## 2026-11-10 (fourth entry) — S1 on 1,525 facts: G2 fails; the uncontrolled comparison passes only because rare subjects are longer

*Amended the same evening, when the co-occurrence counts (F2) finished: the F2 lines under
Results, Exploratory, "What it means" and Open question 2 were filled in, and the output list
updated. The pre-registered verdict is on F1 and did not change.*

### What was done

The small frequency test proposed in the third entry: `04-experiments.md` S1 and getting-started
Step 5, on `EleutherAI/pythia-410m`, on CPU, with the Phase A lens unchanged.

- Code: `experiments/s1_facts.py` (fact sampling and Pile counts), `s1_measure.py` (measurement
  pass), `s1_analysis.py`.
- Facts: PopQA (Mallen et al. 2023; `akariasai/PopQA`, `test.tsv`, 14,267 rows, downloaded to
  `data/popqa/`). 100 facts per relation (25 for `color`), 16 relations, **1,525 facts**, one per
  subject, drawn evenly over five bands of Wikipedia page views inside each relation (seed 0).
  Each becomes a cloze prompt in which the subject is never the first token, for example
  `The capital of {s} is` and `The author of {s} is`; the 16 templates are in `s1_facts.py`.
  Excluded: one-word subjects outside the three place relations, subjects that contain the answer.
- Frequency: exact-match count of the subject string in the Pile training set, from the public
  infini-gram API (index `v4_piletrain_llama`). Counts run from 0 to 15.6M, quartiles
  75 / 1,115 / 13,738, zero for 0.9% of subjects.
- Measurement: one forward pass per prompt; `lens_K16_m32_seed0.pt` read at the last subject token
  and at the last prompt token (where the object is predicted), all 24 layers, full vocabulary,
  float64. Same measures as S0, plus the leverage `x̃ᵀ(X̃ᵀX̃+λI)⁻¹x̃` of the state under the lens's
  fitting statistics. Per fact: the model's output entropy, log p(first token of the object), and
  whether an 8-token greedy continuation contains one of PopQA's accepted answers. 30 minutes on
  16 threads. No sink positions.
- **The reading rule was fixed before the run** and is in the docstring of `s1_measure.py` (script
  sha256 `974271d14e82e601`, printed at the top of `results/phaseA/s1.log`):
  - Spearman correlations within relation, pooled; 95% intervals from 1000 resamples of facts.
  - Primary frequency F1 = log10(1 + subject count). Primary read position = last prompt token.
  - Primary control K1 = subject-token rarity: number of subject tokens, mean and minimum log
    frequency of those tokens in the lens's fitting documents. K2 = K1 + `U_ale` at that layer.
  - A measure "tracks frequency" if its partial ρ with F1 is ≤ −0.10 with the interval excluding
    zero at 7 or more of layers 8–20; "reversed" if ≥ +0.10; "weak" variants at 0.05.
  - Check: the test is informative only if F1 correlates positively with log p(object), interval
    excluding zero.
  - G2 passes if `U_epi` tracks frequency given K1 and `U_ale` does not. G2′ passes if at least
    three of `U_epi`, `U_epi/U_tot`, `D_h`, `D_z` track frequency given K2.
- Outputs in `results/phaseA/`: `s1_facts.json`, `s1_facts.log`, `s1_counts_cache.json`,
  `s1_measures.npz`, `s1.log`; the analysis with all three frequency measures in
  `s1_summary.json`, `s1_summary.png`, `s1_analysis.log`. The first analysis run, made before the
  pair counts were in, is kept as `s1_primary_*`; its F1 and F3 numbers are identical.

Three things happened between fixing the rule and reading the result, none of which changed it:

- The API's default co-occurrence settings returned zero for pairs that do co-occur, so the pair
  counts were restarted with its widest settings. This was before any model run.
- Two of the sampled prompts were among eight used to smoke-test `s1_measure.py`. Only shapes and
  the float64 self-checks were looked at.
- The first analysis run crashed at layer 0 of the final position, where the state is the embedding
  of the token being read and so is identical for every fact of a relation. Those cells are now
  reported as undefined. Layer 0 is not a layer of interest.

### Deviations from the written plan

| Plan said | What was done | Why |
|---|---|---|
| Step 5: `pythia-1.4b`, ~200 triples, most frequent 60 against rarest 60, no controls | `pythia-410m`, 1,525 facts, rank correlation within relation with covariates | 1.4b is not downloaded and its statistics would break the disk cap. The lens pass is cheap, so the larger sample cost 30 minutes. S0 had shown the raw contrast can pass for a trivial reason |
| S1: frequency = subject–object co-occurrence | Primary = subject count (exact). Co-occurrence is secondary (F2); its counts finished after the primary analysis was read | The API only estimates co-occurrence when the subject or the object occurs more than 500,000 times (26% of these pairs; 93% in `country`), and the estimate is often zero for a rare subject |
| S1: mixed-effects regression, frequency deciles | Within-relation rank correlations, bootstrap over facts | Enough for a go/no-go; the full model is left for a full S1 |
| Count requests "about one per second" | One every two seconds after the endpoint returned HTTP 403 six times at one per second | Its rate limit is undocumented; the slower pace has not been throttled |

### Results

Ranges and medians are over layers 8–20. "Disagreement measures" are `U_epi`, `U_epi/U_tot`,
`D_h` and `D_z`.

**Pre-registered.**

| Check | Result | Reading |
|---|---|---|
| Does frequency relate to what the model knows? | ρ(F1, log p(object)) = +0.04, interval −0.01 to +0.10 | **No.** By the rule, the test is not informative about the epistemic reading |
| G2: `U_epi` tracks frequency, `U_ale` does not (final position, K1) | `U_epi` +0.08 (−0.01 to +0.17), "weakly reversed"; `U_ale` −0.21 (−0.26 to +0.07), "tracks". *Clarified 2026-11-13: the brackets are the range of the point estimate over layers 8–20, not intervals* | **Fail**, on both halves |
| G2′: with `U_ale` also fixed (K2), three of four measures track | `U_epi` +0.09, `U_epi/U_tot` +0.09, `D_h` +0.09, `D_z` +0.13: all positive | **No consistent frequency signal**; none has the epistemic sign |

The model knows few of these facts. An accepted answer appears in 6.9% of continuations (4.8%,
7.7% and 8.1% in the rarest, middle and most frequent third); the object's first token is the top
prediction for 2.5%. The model's output entropy does not fall with frequency (ρ = +0.12).

Final position, median partial ρ with F1 and the pre-registered label:

| Held fixed | `U_ale` | `U_epi` | `U_epi/U_tot` | `D_h` | `D_z` |
|---|---|---|---|---|---|
| Nothing (K0) | −0.02 nothing | **−0.14 tracks** | **−0.12 tracks** | **−0.11 tracks** | −0.03 nothing |
| Subject-token rarity (K1, primary) | −0.21 tracks | +0.08 weakly reversed | +0.15 reversed | +0.15 reversed | +0.19 reversed |
| K1 + `U_ale` (K2) | — | +0.09 weakly reversed | +0.09 weakly reversed | +0.09 weakly reversed | +0.13 reversed |
| K2 + model's output entropy (K3) | — | +0.09 weakly reversed | +0.08 weakly reversed | +0.11 reversed | +0.13 reversed |
| K1 + leverage (K4) | −0.18 tracks | +0.01 nothing | +0.08 weakly reversed | +0.08 weakly reversed | +0.12 reversed |

- **With nothing held fixed, the result is the pass condition of Step 5 word for word**: `U_epi` is
  lower for frequent subjects and `U_ale` shows no trend. Holding subject-token rarity fixed turns
  it round.
- **The pre-registered trivial-pass check looked in the wrong place.** It was aimed at the subject
  position, where S0 predicted a raw negative association at shallow layers. That association
  exists but is small (0 to −0.14 at layers 0–6) and K1 removes it. The trivial pass turned up at
  the final position instead.
- **Subject position.** Disagreement rises with frequency from layer 8 whether or not K1 is held
  fixed: K1 gives `U_epi` +0.14, `U_epi/U_tot` +0.14, `D_h` +0.12, `D_z` +0.11, all "reversed";
  `U_ale` +0.01. Holding leverage fixed as well (K4) roughly halves them (+0.05 to +0.10).
- **Secondary, F3 (page views).** Same picture at the final position given K1: `U_ale` −0.15,
  `U_epi` +0.10, the other three +0.15 to +0.20. Weak or nothing at the subject position.
- **Secondary, F2 (co-occurrence).** Subject and object co-occur at least once for 88.7% of
  facts. 25.9% of the counts are estimates, concentrated in `country` (93%), `color` (92%),
  `occupation` (67%), `religion` (58%) and `capital of` (52%). ρ(F1, F2) = +0.64.
  - Unlike F1, F2 relates to what the model predicts: ρ(F2, log p(object)) = +0.19 (+0.14 to
    +0.24), and +0.15 (+0.11 to +0.20) with "accepted answer in the continuation".
  - Final position, nothing held fixed: no measure moves with F2 (−0.04 to +0.06). The
    uncontrolled pass seen with F1 does not appear.
  - Final position, K1: `U_ale` −0.11 "tracks"; `U_epi` +0.08 "weakly reversed"; `U_epi/U_tot`
    +0.12, `D_h` +0.16, `D_z` +0.18, all "reversed". With `U_ale` also fixed (K2): +0.08, +0.12,
    +0.10, +0.15, three of four "reversed".
  - Subject position, K1: `U_epi` +0.06 and `U_epi/U_tot` +0.05, "weakly reversed"; the rest
    nothing.

**Exploratory (added after seeing the above; in `s1_analysis.py` under that label).**

- *The F2 reading holds on exact counts and is not the object's popularity* (added when the pair
  counts came in). On the 1,130 exactly counted pairs the K1 and K2 labels are the same
  (disagreement +0.08 to +0.18; `U_ale` −0.08, "weak"). Holding the object's page views fixed on
  top of K1 changes nothing (+0.08 to +0.16). F2's link to log p(object) is +0.16 with object
  page views and F1 held fixed, +0.13 on exact counts. Its link to answering correctly is
  weaker: +0.08 with those held fixed, and 0.00 (−0.05 to +0.05) on exact counts. The exact
  subset holds only 43 of the 105 facts the model gets right, because the estimated counts sit
  in the relations it knows best. With F1 held fixed on top of K1, F2 leaves +0.03 to +0.09:
  co-occurrence adds little beyond subject frequency.

- *The control that turns the sign is subject length.* Holding only the number of subject tokens
  fixed reproduces K1 (`U_ale` −0.20; disagreement +0.07 to +0.18). Holding only the token
  frequencies fixed leaves the raw picture (−0.09 to +0.04). Rare subjects are longer:
  ρ(F1, number of subject tokens) = −0.63.
- *Disagreement is higher on facts the model gets right.* Against "accepted answer in the
  continuation", given K1: `U_epi/U_tot` +0.10, `D_h` +0.14, `D_z` +0.14, nonzero at 12 or 13 of
  13 layers. With `U_ale` and the model's own output entropy also fixed (K3): +0.06, +0.08, +0.08.
  Only 105 facts are right, so this is a lead, not a result.
- *Most relations are at floor.* 0% right in seven relations (author, director, screenwriter,
  composer, father, mother, occupation) and at most 2% in two more. Above floor: capital 15%,
  capital of 31%, country 12%, sport 19%, genre 8%, religion 4%, color 52% (25 facts, and the
  substring match is lenient there). The reversed sign is strongest where the model knows nothing
  (author, director, producer, screenwriter: +0.24 to +0.38 for the entropy-free measures). In
  the three place relations `U_epi`
  in nats is negative (−0.16, −0.24, −0.16), but `U_ale` is negative too in two of them and the
  entropy-free measures are near zero or positive in those two. Only `country` shows a negative
  entropy-free association (−0.17 to −0.22). With 100 facts per relation the standard error is
  about 0.1.

### What it means for H0–H10 / gates

- **G2 fails on `pythia-410m`.** `07-risks.md` says what follows: retreat to the "readability"
  claim (R2).
- **It is a failure to find support, not a clean refutation.** The model knows 7% of these facts
  and subject frequency barely moves that, so there was little knowledge gradient for epistemic
  uncertainty to follow. A fair test needs a model and fact set where frequent facts are known
  and rare ones are not.
- **The failure is not only an uninformative frequency measure** (amended). Co-occurrence does
  move what the model predicts (ρ = +0.19 with log p(object)), and against it the disagreement
  measures have the same reversed sign, on exact counts too. The gradient is still shallow: F2's
  link to answering correctly vanishes on exactly counted pairs once object popularity and F1 are
  held fixed. This makes a pass on a larger model less likely than the first version of this
  entry implied, without settling it.
- **The Step 5 gate as written is unsafe** (R10 realised). On this data it passes without controls
  and reverses with them. Any S1 has to hold subject length in tokens fixed or match on it. A note
  is added to `09-getting-started.md`.
- **Three results now have the same sign.** The Phase A panel, S0 and S1 all find more entropy-free
  disagreement where the model knows or commits, not less. The S11 predictions in §3.6 stay
  withdrawn and Phase B stays on hold.
- **N4 (frequency grounding) is unsupported and not fairly tested.**
- **A possible use with the opposite sign.** Disagreement predicts whether the model answers
  correctly, a little, beyond the model's own entropy. A detector does not care about the sign;
  G4 asks only for signal over `U_tot`. This is post hoc on 105 positives and needs its own test.

### Decisions taken

- **D-23:** S1 reading rule as stated above (within relation, final position and K1 primary,
  thresholds 0.10 and 0.05, layers 8–20), fixed before the run. Facts from PopQA with the 16 fixed
  templates.
- **D-24:** Frequency for this test is the exact subject count; co-occurrence is secondary, fetched
  with the API's widest settings, at no more than one request every two seconds.

**Proposed, not taken (for Artem):** treat the epistemic reading as unsupported on `pythia-410m`
and stop spending on it there; decide between (a) reframing around readability, with "disagreement
marks what the model knows" as the lead to test next, and (b) one fair re-test of G2 on a model
with a real knowledge gradient (`pythia-1.4b` or larger, which needs the disk cap raised).

### Open questions

1. Why does disagreement at the final position rise with the number of subject tokens? Position
   in the prompt and "many sub-word pieces upstream" are not separated here.
2. Does co-occurrence frequency (F2) relate to what the model knows where subject frequency does
   not? Answered (amended): yes for the probability of the object (+0.19; +0.16 with object
   popularity and F1 fixed), barely for answering correctly. The reversed sign holds against F2.
3. Is the "higher on facts the model gets right" lead real? It needs a fact set where the model is
   right often enough, and a comparison against the standard baselines.
4. Carried over: `D_h` is partly leverage (K4 halves the subject-position association) but not
   only; guard reads the wrong memory figure; disk cap; Phase 0 full-text reads; stale "cached"
   claims in README, `03` and `06`.

---

## 2026-11-10 (third entry) — S0 on 49k held-out positions: G1 passes, but lens disagreement is highest where the model is confident

### What was done

Phase A′ of [`10-epistemic-steering-proposal.md`](10-epistemic-steering-proposal.md) §5: experiment
S0 (gate G1) on `EleutherAI/pythia-410m`, on CPU, with the Phase A lenses unchanged.

- Code: `experiments/s0_measure.py` (measurement pass) and `experiments/s0_analysis.py`.
- Run: `s0_measure.py --windows 1024 --positions 48` — 49,152 positions from 543 held-out
  documents (held-out windows 128–1151; G0 used windows 0–127), all 24 lens layers, full
  vocabulary, float64. Main ensemble `lens_K16_m32_seed0.pt` at every position; tempered ensemble
  `lens_K16_m2_seed0.pt` at every 4th (12,288). 3 h 7 min on 16 threads.
- **The reading rule was fixed before the run** and is in the docstring of `s0_measure.py`: layers
  of interest 8–20; G1a and G1b as in `04-experiments.md` S0; a measure "survives" entropy control
  if its partial Spearman correlation with a target, given `U_ale` at that layer (50 quantile bins),
  is ≥ 0.10 in absolute value with the 95% document-bootstrap interval excluding zero at 7 or more
  of the 13 layers. Targets: T1 the model's own next-token loss, T2 the lens's reading error
  `KL(model ‖ lens)`. The epistemic reading predicted a **positive** sign for T1.
- Intervals: 500 resamples of documents, ranks and bins held fixed (an approximation).
- Outputs: `results/phaseA/s0_measures.npz`, `s0_summary.json`, `s0_summary.png`, `s0.log`,
  `s0_analysis.log`.
- On these positions the model has perplexity 9.77 and top-1 accuracy 0.536.

### Deviations from the written plan

| Plan said | What was done | Why |
|---|---|---|
| S0 on a designed mix (facts, nonsense entities, code, arithmetic, translation) | Natural held-out Pile text | It is the distribution the lens was fitted on and needs no prompt writing. The designed kinds were covered, thinly, by the 36-prompt panel in Phase A. A designed mix is still owed |
| Rank stability across posterior constructions P1/P2/P4 | Ordinary bootstrap vs tempered bootstrap (2 of 32 chunks), plus split-half of the ordinary one | P2 and P4 are not implemented |

### Results

All correlations are Spearman, across positions, per layer. Ranges are over layers 8–20.

**Pre-registered.**

| Check | Result | Reading |
|---|---|---|
| G1a: ρ(`U_epi`, `U_ale`) | 0.47 (layer 8) rising to 0.76 (layer 20); below 0.7 at 10 of 13 layers, 0.73–0.76 at layers 18–20 | **Pass** (< 0.9 everywhere); the 0.7 target is missed at layers 18–20 |
| G1b: `U_epi` rank stability across the two ensembles | 0.92–0.96 (split-half of the main ensemble 0.94–0.96) | **Pass** (> 0.8) |
| A′, T1 model loss, given `U_ale` | `U_epi` −0.45 to −0.25; `U_epi/U_tot` −0.45 to −0.26; `D_h` −0.44 to −0.28; `D_z` −0.46 to −0.30. All 13 layers, every interval excludes zero | All four "survive", **with the sign opposite to the epistemic prediction** |
| A′, T2 lens reading error, given `U_ale` | `U_epi` +0.20 to +0.30; `U_epi/U_tot` +0.18 to +0.26; `D_h` +0.25 to +0.32; `D_z` +0.23 to +0.30. All 13 layers | All four survive, positive |

The entropy-free measures are weakly *negatively* correlated with lens entropy (`U_epi/U_tot`
−0.27 to −0.16, `D_h` −0.18 to −0.10, `D_z` −0.26 to −0.13) and are more rank-stable than `U_epi`
(`D_h` and `D_z` 0.95–0.96). Entropy alone, for comparison: ρ(`U_ale`, T1) rises from 0.21 at
layer 8 to 0.69 at layer 20.

**Secondary (declared in the analysis script before the run, not part of the rule).** With the
model's own output entropy held fixed as well, the association with the model's loss vanishes for
every measure at every layer: |partial ρ| ≤ 0.012 across all 24 layers. The model is calibrated on
average on this text (mean loss 2.280 nats, mean output entropy 2.291), so its own entropy already
carries everything predictable about its loss.

**Exploratory (added after seeing the above; in `s0_analysis.py` under that label).**

- *Disagreement is higher where the model ends up confident.* Correlation with the model's output
  entropy: `U_epi/U_tot` −0.57 to −0.33, `D_h` −0.54 to −0.32, `D_z` −0.57 to −0.45. This is what
  produces the negative T1 result. `U_epi` in nats goes from −0.27 at layer 8 to +0.51 at layer 20
  because it inherits the lens's entropy; with `U_ale` held fixed it is −0.53 to −0.36 like the others.
- *It is not only token rarity.* Disagreement is higher on rare current tokens: ρ(`D_h`, log
  frequency in the fitting documents) = −0.78 at layer 0, −0.38 at layer 8, −0.21 at layer 20. Holding
  that frequency fixed leaves the link to the model's output entropy almost unchanged (`D_h` −0.52
  to −0.32).
- *The reading-error result gets stronger, not weaker, under more control.* T2 with the model's
  output entropy also held fixed: `U_epi` +0.24 to +0.44, `D_h` +0.31 to +0.46, `D_z` +0.30 to +0.46.

**Against Phase A.** The 36-prompt panel overstated the entropy coupling at mid depth (0.59–0.83 at
layers 4–16 there; 0.40–0.65 here). Its other reading, that entropy-free disagreement is larger for
known facts than for fictitious entities, is the same sign as what is found here on 49k positions.

### What it means for H0–H10 / gates

- **G1 passes; H0 holds on natural text.** `U_epi` is not a monotone transform of `U_ale`, and
  its ranking of positions does not depend on which bootstrap is used. R1 is reduced. Above layer 17
  `U_epi` in nats is too entangled with entropy to use alone; `D_h`, `D_z` or `U_epi/U_tot` are not.
- **R2 is now the finding, not just the risk.** What the lens posterior measures beyond entropy is
  (i) how unreliable the lens reading is at that position and (ii) how unusual the state is. On
  natural text it is *anti*-correlated with the model's own uncertainty. The fallback claim in the
  README ("a depth-resolved measure of residual-stream readability") is supported. The claim that
  it is the model's epistemic uncertainty is not.
- **Loss on in-distribution text cannot arbitrate the epistemic reading.** Because the model is
  calibrated there, no internal signal can predict its loss beyond its own output entropy. Epistemic
  validation has to come from S1, S2 or out-of-distribution text. This removes one cheap test from
  the toolbox and should be remembered when choosing baselines for S6.
- **S1 can pass for a trivial reason.** Disagreement already falls with *token* frequency, strongly
  at shallow layers. "`U_epi` decreases with entity frequency" will therefore come out true through
  the rarity of the subject's tokens alone. S1 needs subject-token frequency as a covariate or a
  matched design, and its informative layers are the deep ones.
- **S11 (H7–H10).** The predictions in §3.6 of the proposal assumed that more disagreement means the
  model knows less. Phase A and S0 both say the association runs the other way. §3.6 should be
  treated as withdrawn, not merely unverified. A direction built from `D_h` or `D_z` would be a
  "hard to read / unusual state" direction; what steering along it does is an open question, not a
  predicted effect.
- **N3 (Δ = ECD − LID) is not tested here**, but its premise that unresolved disagreement alongside
  commitment is the abnormal case needs checking: on natural text, commitment and entropy-free
  disagreement go together.

### Decisions taken

- **D-21:** S0 reading rule as stated above (layers 8–20, thresholds 0.10 and 0.05, document
  bootstrap), fixed before the run.
- **D-22:** S0 run on natural held-out text; the designed mix is deferred, not dropped.

**Proposed, not taken (for Artem):** hold S11 Phase B; run the small frequency test on
`pythia-410m` with a subject-token-frequency control as the last cheap test of the epistemic
reading; decide after it whether the programme leads with "readability" or stops.

### Open questions

1. Why are states that lead to confident predictions harder for the lens to read? Mid-word
   positions and rare-token contexts are candidates; neither is tested.
2. Is `D_h` simply the leverage (Mahalanobis distance) of `h_l`? Control C4 in the proposal would
   answer it and needs no model run beyond the statistics already on disk.
3. Does the sign survive a larger model (`pythia-1.4b`), a lens trained on cross-entropy instead of
   ridge in residual space, and a designed prompt mix?
4. Carried over, still open: guard reads the wrong memory figure; project disk at 13.1 GiB of the
   15 GiB cap; Phase 0 full-text reads; stale "cached" claims in README, `03` and `06`.

---

## 2026-11-10 (later) — Phase A done on pythia-410m: G0 passes; eyeball test does **not** support the epistemic reading

### What was done

Phase A of [`10-epistemic-steering-proposal.md`](10-epistemic-steering-proposal.md), i.e.
getting-started Steps 2–4, on `EleutherAI/pythia-410m` (revision `9879c9b5`), **on CPU**.

- Code: `src/bayeslens/{hooks,corpus,stats,probe,uncertainty}.py`, `lens/ensemble.py`,
  `experiments/step2_ridge_lens.py`, `step3_posterior.py`, `step4_decomposition.py`,
  `step4b_sharpness_check.py`, `tests/test_uncertainty.py` (6 analytic tests, all pass).
- Run: `experiments/step2_ridge_lens.py --out results/phaseA` with defaults — 1,793 Pile-10k
  documents → 3,906 windows of 512 tokens (1.99M tokens after filtering), 32 chunks, `K = 16`,
  `λ_rel = 1e-3`, seed 0, 16 threads, 52 minutes. Held-out: the last 1,000 documents of the seeded
  permutation; G0 used 16,384 positions from 51 of them.
- All outputs and logs are in `results/phaseA/`. Not a git repository, so no commit hash.

### Deviations from the written plan (all forced by measurements)

| Plan said | What was done | Why |
|---|---|---|
| Run on GPU with `guard.preflight()` | CPU | The guard refused: it read 3.4 GiB free while the GPU was idle (0% utilisation) and `MemAvailable` was ~70 GB. On this unified-memory box `torch.cuda.mem_get_info()` counts page cache as used. **The guard was not modified.** |
| Read layers from `output_hidden_states` | Forward hooks | In transformers 5.14.1 the last entry of `hidden_states` is already past the final LayerNorm. Step 1 therefore applied the norm twice on its last row |
| PCA-reduced lens input, `p = 256`, no skip | Full-rank affine lens with a residual target (`ĥ_L = h_l + [h_l,1]·W`) | The `p = 256` lens **fails G0**: see result 2 |
| ~64 chunks, float64 | 32 chunks, stored float32 (packed), 4.6 GB | Full rank at 64 chunks would break the 15 GiB project cap |
| Use every position | Drop "sink" positions (0.46%) | Position 0, the end-of-text separator and some early newlines have norms 30–40× the median at mid depth and would dominate least squares. The split is cleanly bimodal (nothing between 3× and 30×) |

### Results

**1. Step 1 correction.** For `"The capital of France is"` the true model output is `' Paris'` 0.15,
entropy 4.87. The 2026-08-04 entry's last row (0.19, and the entropy at "L24") was the
double-LayerNorm artefact. The "late layers hedge" observation stands and is stronger: the lens
reads `' Paris'` at 0.96 at layers 20–21 and 0.79 at layer 23, yet the model outputs 0.15. The last
block does something to this prompt that an affine lens fitted on general text does not capture.
`step1_logit_lens.py` is fixed.

**2. Lens form** (side test, 122k training tokens, 6k held-out positions; perplexity):

| layer | logit lens | p=256 no skip | p=256 skip | p=512 skip | full rank |
|---|---|---|---|---|---|
| 2 | 87,760 | 7,898 | 5,359 | 4,268 | 3,390 |
| 12 | 1,470 | 1,232 | 469 | 380 | 308 |
| 18 | 148 | 237 | 68.5 | 61.8 | 55.9 |
| 23 | 29.0 | 104 | 25.1 | 24.6 | 24.0 |

The top 256 principal components keep only 63–79% of the variance, and the discarded directions
carry real predictive information.

**3. G0 — PASS** (full run, 16,384 held-out positions). Ridge-lens perplexity falls monotonically
with depth (11,210 at layer 0 → 174 at layer 12 → 12.6 at layer 23; model 10.4) and beats the logit
lens at all 24 layers (logit lens: 893,686 / 1,010 / 15.2). Float32 chunk storage changes the lens
by ≤ 3.3e-6 relative to the float64 total.

**4. Step 3 — the posterior is tight; top-token disagreement barely distinguishes the prompts.**
Layers (of 24) where the 16 members do not all pick the same top token:

| | France | Zqthar | "He picked up the" |
|---|---|---|---|
| Ordinary bootstrap (~1.99M tokens per member) | 5 | 5 | 6 |
| 2 of 32 chunks per member (~124k tokens) | 13 | 18 | 15 |

All members agree on `' Paris'` from layer 18. On Zqthar all 16 agree on `' Z'` at layers 20–23.
The pass condition "on a nonsense entity they visibly disagree" is **not met** with the ordinary
bootstrap and only weakly with the tempered one.

**5. Step 4 — one of three eyeball predictions holds.** `U_epi` in nats, ordinary bootstrap:

| | Predicted | Observed |
|---|---|---|
| France | `U_epi` collapses mid-network | Yes: 0.011 (L8) → 0.0027 (L18) → 0.0007 (L20) |
| Zqthar | `U_epi` stays high | Partly: 2–6× France at L18–20 (0.0051, 0.0048), but it also falls to 0.0009 by L23 |
| "He picked up the" | `U_ale` high, `U_epi` **low** | `U_ale` high (5–7), but `U_epi` is the **highest** of the three at mid depth (0.016 at L8) |

The same holds for the 12-prompt panel per kind (`results/phaseA/step4_panel_m32.png`): open-ended
prompts have the highest `U_epi` at layers 1–16; known and fictitious are indistinguishable up to
layer ~17.

- **Scale.** `U_epi` is 0.02–0.4% of `U_tot` with the ordinary bootstrap and roughly 10–16× larger
  with 16× less data per member. Its size is set by how much text the lens saw.
- **Depth envelope.** `U_epi → 0` at the last layers for every prompt, because the lens becomes
  exact there. A falling curve is not by itself evidence of "collapse".
- **Numerics.** KL form and entropy difference agree to 2e-15 nats. The top-128 coarsening loses up
  to 53–56% of `U_epi`: the disagreement is spread over the tail of the vocabulary.

**6. Step 4b — why: `U_epi` in nats mostly tracks how flat the distribution is.**
Across the 36 panel prompts, Spearman ρ(`U_epi`, `U_ale`) is 0.59–0.83 at layers 4–16 and 20
(0.36 at L18, 0.13 at L22, −0.55 at L23). Two measures that do not depend on how peaked `p` is —
relative spread of the members' `ĥ_L` (`D_h`) and logit spread over the top 100 tokens (`D_z`) —
go the **other way** from layer 18:

| layer | fictitious / known: `U_epi` | `D_h` | `D_z` |
|---|---|---|---|
| 16 | 1.38 | 0.94 | 0.75 |
| 18 | 1.38 | 0.70 | 0.35 |
| 20 | 3.61 | 0.66 | 0.38 |
| 22 | 0.93 | 0.66 | 0.30 |

So the "fictitious is 3.6× higher at layer 20" reading is an entropy effect: known prompts have a
peaked distribution (`' Paris'` 0.96), which suppresses `U_epi` in nats. In logit space the lenses
disagree about **2.6× more on the known facts**, and that gap opens at layer 18, exactly where the
answer is retrieved (`D_z` for known prompts: 0.021 at L16 → 0.043 at L18; fictitious flat at
0.015).

*Caveats on result 6:* 36 prompts, one template for known/fictitious, a 410M model that is marginal
on facts, and known prompts are 1–3 tokens shorter than fictitious ones. Ratios are ≈ 1 at layers
4–14, so prompt length alone does not explain the jump at 18.

### What it means for H0–H10 / gates

- **G0: passed.** The sensor is trustworthy as a decoder.
- **H0 / G1 (R1) is now the live risk.** ρ ≈ 0.6–0.8 is below the 0.9 kill threshold but far from
  the "ideally < 0.7" target, and the entropy-free measures have the opposite sign to the
  hypothesis. S0 on thousands of held-out tokens is cheap now and should run before anything else.
- **R2 has its first evidence, and it is unfavourable.** The lens posterior appears to measure how
  unusual a residual state is relative to general text. A state carrying a specific retrieved answer
  is unusual; a state falling back to a generic continuation is not.
- **H1 / ECD needs a depth normalisation** (the envelope), e.g. `U_epi` relative to its corpus mean
  at that layer.
- **S11 (steering) predictions are in question.** H7–H9 assumed "more lens disagreement ≈ less
  known". The balanced stratification in §3.2 of the proposal is now essential, not optional, and
  the sign of the effect should not be assumed.
- **Top-k = 128 (method §5) discards about half of `U_epi`** at some layers. Revisit before the
  Laplace-bridge work.

### Decisions taken

Implementation choices made by Claude during the run; overturn any of them if you disagree.

| # | Decision | Rationale |
|---|---|---|
| D-17 | Full-rank ridge lens with residual target replaces the `p = 256` PCA lens | The PCA lens fails G0 (result 2) |
| D-18 | Exclude sink positions from all lens statistics; never read a sink position | Bimodal norm outliers would dominate least squares |
| D-19 | Capture the residual stream with hooks, never `output_hidden_states` | The last entry is post-LayerNorm in this transformers version |
| D-20 | Compute `U_epi` from the KL form | No cancellation (R7); verified against the entropy difference |

### Open questions

- **Run S0/G1 next**, on held-out natural text, with `U_epi` in nats, `U_epi/U_tot`, `D_h` and `D_z`
  side by side. Decide then which quantity (if any) deserves the name "epistemic".
- Is the layer-18 jump in `D_z` for known facts a general signature of retrieval? If so it is a
  finding in its own right (a label-free retrieval detector), with the opposite sign to H1.
- Fix `guard.py` to read `MemAvailable` on this box? Until then every GPU run is refused.
- Project disk is 12.9 GiB of the 15 GiB cap (4.6 GiB statistics, 3.4 GiB for two ensembles).
  `05-compute-and-infra.md` says 40 GB; the guard says 15.
- `pythia-1.4b` (not on disk) is needed before any claim about facts.

---

## 2026-11-10 — Control direction scoped; steering proposal (S11) written; cache claims found stale

### What was done

- Scoped the "write side" of the lens: using `U_epi` / `U_ale` to steer the residual stream, and
  related ideas (Gaussian-process views, model editing, implantation, safety uses).
- About 40 web searches by Claude, in one session. **Every finding below is `[SNIP]`**: search
  snippets and abstracts, no full texts. OpenReview could not be searched for ICLR 2027 submissions.
- Read the local docs and checked the machine and the Hugging Face cache directly.
- No code written, no experiments run. `results/` is still empty.

### Results

**1. Machine state (measured).** GPU idle (0% utilisation); about 43 GB held by three other
processes (vLLM, llama-server, one Python job); about 66 GB RAM available; 185 GB disk free.
`.venv` works: torch 2.13.0+cu130, transformers 5.14.1.

**2. Several "cached" claims in the docs are stale.** Checked with `du` on the cache folders:

| Asset | Docs say | On disk |
|---|---|---|
| `Qwen3-0.6B-Base` | cached | absent |
| `Qwen3-1.7B-Base` | cached | empty stub (12 KB) |
| `bluelightai/clt-qwen3-0.6b-base-20k` | cached (basis for D1's ranking) | empty stub |
| `pythia-70m` | cached | config only |
| `gemma-3-12b-pt`, `lapa-12b-pt` | — | config only |
| `pythia-410m` | — | **present** (872 MB) |
| `gemma-3-12b-it`, `lapa-v0.1.3-instruct` | — | **present** (23 GB each) |
| Gemma Scope 2 residual SAEs, 12b `pt` and `it` (layers 12/24/31/41) | — | **present** |
| `neuronpedia/jacobian-lens` for `gemma-3-12b-pt` | — | **present** (1.3 GB) |
| `pile-10k` | — | **present** (32 MB) |

**3. Core construction (N1/N2): still no direct pre-emption** in four more targeted searches. One
gap in the audit: **Gaussian Process Probes** (arXiv 2305.18213, NeurIPS 2023) puts a distribution
over probes and splits epistemic from aleatory uncertainty. Not in `01`. From the abstract it uses
concept classifiers on image models, with no vocabulary decoding and no depth trajectories.

**4. Steering literature is absent from `01` and is crowded.** None of these are in the audit:

| Lead | Bears on |
|---|---|
| Ferrando et al., *Do I Know This Entity?* (2411.14257) — SAE latents steer refuse/hallucinate | S11 H7/H9: effect already shown |
| Bakos et al., Findings of EMNLP 2026.1324 — abstain/hallucinate/correct axis | Same |
| *Language Models Can Coarsely Modulate Entropy Under Instruction* (ICML 2026) | S11 control C2 |
| *Two Refusals or One?* (ICML 2026); *The Confidence Manifold* (2602.08159); EAST (2406.00244) | Supervised or entropy steering neighbours |
| Ahdritz et al. (2402.03563); *Mind the Ambiguity* (2601.17284) | Epistemic/aleatoric probed, not steered |
| *On the Effect of Uncertainty on Layer-wise Inference Dynamics* (2507.06722, ICML 2025) | **H2** — reports trajectories for certain and uncertain outputs are largely aligned |
| *Uncertainty as Feature Gaps* (2510.02671, ICLR 2026) | N1/N2 neighbour, read-only |
| *Confidence Regulation Neurons* (2406.16254) | H3; the "late layers hedge" observation of 2026-08-04 |
| J-lens (2607.15495), J++ lens, 2608.25347 | A posterior over the Jacobian lens was not found; high scoop risk |

Not found: steering directions derived from a posterior without labels; epistemic and aleatoric
steered separately with a behavioural dissociation.

**5. Gaussian-process view.** Published in five senses (infinite-width limits, linearised Laplace,
GP attention, in-context learning as kernel regression, GP probes). Mechanistic evidence exists
only for small transformers trained on GP data. The lens posterior is already a GP with a linear
kernel on the residual stream. Leads: 2605.08475, 2605.26713, 2602.11863, 2303.02444, 2502.20525,
2406.00793, 2606.17832.

**6. Model editing.** RLSEdit (2601.15686) already does soft recursive-least-squares editing, so
"ROME as a Kalman update with a gain" is taken as a method. Hase et al. (2406.19354) name editing
credences as an open problem. Gu et al. (ACL 2026.1502) measure uncertainty growth after edits —
a neighbour for §3.3 of `weights-edit-as-a-tool-docs/08`.

**7. Implantation and safety.** *Believe It or Not* (2510.17941) and *Layer of Truth* (2510.26829)
are the nearest work to S2 with a behavioural outcome. For D2: *Unlearners Can Lie* (May 2026; the
ID 2605.08765 is inferred from a search listing and unconfirmed) and 2602.22562 use internal
signals to separate removal from suppression, so **D2 as written is partly pre-empted**. For
sandbagging: *Auditing Games* (2512.07810) uses supervised probes.

### What it means for H0–H6 / gates G0–G5

- **H2 has a new caution.** 2507.06722 must be read in full before Phase 3; it may bear directly on
  whether `ECD` and `LID` can dissociate.
- **R2 can be tested causally and early.** Steering along lens-derived directions and watching
  behaviour needs only Phase 0. Proposed as S11 with H7–H10 and gates G6–G8.
- **N1 needs GPP in the comparison table** before any novelty claim.
- G0–G5 are unchanged.

### Decisions taken

| # | Decision | Rationale |
|---|---|---|
| D-14 | **Focus on steering epistemic and aleatoric uncertainty separately.** Proposal and plan in [`10-epistemic-steering-proposal.md`](10-epistemic-steering-proposal.md) | Cheapest causal test of R2; the label-free derivation and the aleatoric arm were not found in the search |
| D-15 | Park the GP wind tunnel (D12) | Not a language model; recorded as an idea only |
| D-16 | Record implantation dose-response and exchange rate as D14; do not schedule it yet | Natural second half of S11, but it needs the S2 run; revisit after G7 |

### Open questions

- Phase 0 of the proposal: read in full the papers marked *read first* in `10` §8.
- Merge the new leads into `01` with proper tags; add GPP to the N1 comparison.
- Fix the stale "cached" claims in `README.md`, `03` (model roster, Phase 0) and `06` (D1).
- Search OpenReview for ICLR 2027 submissions (still not done; first requested 2026-09-09).
- Whether S11 becomes the workshop paper (D-08) or the mechanism section of Paper 2 — decide after
  G7.
- Whether Lapa is continued pretraining of `gemma-3-12b-pt` on the Lapa corpus. If so, the model
  pair is a natural implantation experiment at 12B scale.

---

## 2026-09-09 — Literature refresh; novelty narrowed, core claim survives

### What was done

- Re-ran targeted searches across arXiv and OpenReview for posterior/tuned/logit lenses, layerwise
  epistemic uncertainty, uncertainty decomposition, and hallucination detection through depth.
- Read the complete HTML text of **TriLens** v1 and checked its method, supervision, ablations,
  cross-dataset tests, per-layer analysis, DoLa comparison, and efficiency appendix.
- Inspected the abstracts and relevant method sections of the most consequential newly surfaced
  papers. These remain `[ABS]` in the audit until their full text is read.
- Checked local project state. Phase 0 has not advanced beyond the recorded CPU logit-lens test:
  `results/` is empty and there is still no ridge/tuned lens or posterior implementation.

### Results

1. **No direct pre-emption found in the targeted search.** No surfaced work places a posterior over
   tuned-lens translators and computes a vocabulary-space BALD decomposition at every layer. This is
   a search result, not proof of absence; N1/N2 remain provisional until the final submission search.
2. **TriLens is now `[READ]`, and the July characterization holds with one important refinement.** It
   uses a supervised probe on a `3L` feature of MHSA, FFN, and residual-stream logit-lens entropies,
   not merely residual entropy. It reports strong within- and cross-dataset detection, but has no
   posterior, no epistemic/aleatoric split, and no ECD. Source:
   [arXiv 2606.01033](https://arxiv.org/html/2606.01033v1).
3. **HalluTracer is the main post-audit depth competitor.** It learns a truthfulness direction at
   every layer and averages the resulting logits before answer generation. It pre-empts broad claims
   about using all layers or depth trajectories for hallucination detection, but not the specific
   posterior-spread/ECD–LID hypothesis. Source:
   [arXiv 2608.16353](https://arxiv.org/abs/2608.16353).
4. **A major earlier paper was missing from the July audit.** Liu et al.'s ICLR 2026 paper perturbs
   model parameters or hidden activations during repeated generation to approximate Bayesian model
   uncertainty and improve hallucination detection. This is the strongest model-posterior comparator
   for P1/P2, though it does not construct a lens posterior or a layerwise BALD trajectory. Source:
   [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d032263772946dd5026e7f3cd22bce5b-Abstract-Conference.html).
5. **The validation burden has increased.** *A Unified Risk View of Uncertainty* argues that common
   epistemic/aleatoric quantities and proxy evaluations need not align with oracle uncertainty. Its
   semi-synthetic posterior-risk framework supports our insistence on controlled ground truth, while
   requiring us to show what lens BALD measures under a known generative process. Source:
   [arXiv 2608.05995](https://arxiv.org/abs/2608.05995).
6. **Uncertainty is not a universal hallucination proxy.** Agnimo et al. find highly variable and
   often weak associations across models and hallucination types. H2 must therefore be evaluated by
   hallucination regime and by incremental information over total entropy, not only pooled AUROC.
   Source: [arXiv 2605.27016](https://arxiv.org/abs/2605.27016).
7. Lower-priority but relevant additions are UAT-Lite's MC-dropout layerwise variance attribution
   for encoder classifiers ([2602.02952](https://arxiv.org/abs/2602.02952)), TrapQA's separation of
   missing knowledge from biased latent inference ([2607.00447](https://arxiv.org/abs/2607.00447)),
   SpanUQ's supervised single-pass distillation of span uncertainty
   ([2607.05721](https://arxiv.org/abs/2607.05721)), and a visual logit-lens study separating visual
   uncertainty from contextual priors ([2608.07302](https://arxiv.org/abs/2608.07302).

### What it means for H0–H6 / gates G0–G5

- **H0/G1 becomes stricter:** low correlation between `U_epi` and `U_ale` is necessary but no longer
  sufficient. Each term must also align with an oracle manipulation in S1/S2 and remain stable across
  posterior constructions.
- **H2/G3 survives but must be stated narrowly:** the novelty is the measured dissociation between
  point-prediction lock-in depth and posterior-spread collapse depth, not the generic use of layerwise
  trajectories. Compare directly against TriLens and HalluTracer and report results separately for
  intrinsic, extrinsic, ambiguous, and reasoning failures.
- **H3/H4 must beat attribution-only alternatives:** TriLens already separates MHSA/FFN entropy and
  UAT-Lite attributes variance by layer. N5 requires *posterior-derived epistemic reduction* plus
  causal necessity/sufficiency, not a descriptive module plot.
- **H5 must distinguish the intervention:** inference-time uncertainty-aware intervention is not new.
  The claim is specifically epistemic-proportional shrinkage driven by a lens posterior, with
  calibration at matched accuracy and a measured cost advantage over sampling/perturbation methods.

### Decisions taken

| # | Decision | Rationale |
|---|---|---|
| D-10 | Add **HalluTracer** and **noise injection** as mandatory Phase-3 baselines | They are the closest full-depth supervised and model-perturbation comparators respectively. |
| D-11 | Retire any broad claim that layerwise uncertainty, full-depth aggregation, module-specific entropy, or uncertainty-aware inference is new | TriLens, HalluTracer, UAT-Lite, and Liu et al. already occupy those broader claims. |
| D-12 | Define N3 only as the **ECD–LID dissociation measured from a posterior lens** | This remains distinct from entropy trajectories and truth-logit averaging. |
| D-13 | Treat controlled oracle alignment as part of the minimum evidence for the word **epistemic** | Posterior-risk work and the lens-vs-model caveat make proxy-only validation inadequate. |

### Open questions

- Full-read HalluTracer, Liu et al., posterior risk, and Agnimo et al.; current entries are `[ABS]`.
- Determine a fair compute-matched protocol for bootstrap lens, model/activation noise injection,
  and HalluTracer.
- Specify an oracle uncertainty target for S2, not only correlations with correctness or frequency.
- Search public ICLR 2027 submissions when available; the September 9 search exposed the conference
  group but no relevant public submission.

---

## 2026-08-04 — Step 0 (environment) and Step 1 (logit lens) complete ✅

### Environment — working

`.venv` created. **torch 2.13.0+cu130 runs on the GB10** (`sm_121`, capability `(12,1)`), bf16 matmul
verified — risk **R8 is retired**. Stack: transformers 5.14.1, numpy 2.5.1, scipy, pandas,
matplotlib. Installed `--no-cache-dir` to save disk; venv ≈ 5.2 GB.

Torch version chosen by copying what already works on this box (`mechint-safety-intro-workshop`
2.10.0+cu130, `TransformerLens` 2.13.0+cu130) rather than guessing — as planned in D-09.

### ⚠ Shared-machine situation has changed materially

| | 2026-07-26 | 2026-08-04 |
|---|---|---|
| GPU memory used by others | ~3 GB | **~87 GB** (3 processes) |
| GPU utilisation | 0% | **96%** |
| Free disk | 153 GB | **70 GB** |

GPU free fell from 56 GiB to **4.6 GiB within minutes** during this session. The box is under heavy
use by other research. **All GPU work is deferred.**

### `src/bayeslens/guard.py` — politeness enforced in code, not by memory

`preflight()` surveys the machine and **exits rather than competing**: requires ≥12 GiB GPU free,
≥25 GiB disk free, GPU utilisation ≤90%, project footprint ≤15 GiB; then caps our process at 15% of
device memory. Every GPU-touching script must call it.

It fired correctly on its first real invocation (4.6 GiB free, 96% util → refused). **Working as
intended.**

*Known gap:* `project_gib` measures the repo only; HF model downloads land in `~/.cache/huggingface`
and are not counted. Track separately.

### Step 1 — logit lens on `pythia-410m`, CPU only ✅

Ran on CPU to avoid GPU contention entirely (410m is small enough — a few seconds per prompt).
`experiments/step1_logit_lens.py`. 24 layers, d=1024.

**Pass condition met:** `" Paris"` enters the top-5 and stays, first reaching top-1 at **layer 19/24**.
Hidden-state extraction, final LayerNorm and unembedding are all validated.

**The trajectory is textbook, and the three probe prompts already dissociate:**

| Prompt | Min entropy | Behaviour |
|---|---|---|
| `"The capital of France is"` | **1.58** @ L18 | Sharp collapse at L18 (5.07 → 1.58); `' France'` 0.50 / `' Paris'` 0.39, then `' Paris'` 0.65–0.69 through L19–22 |
| `"The capital of Zqthar is"` | 3.64 @ L17 | **No collapse.** Same syntactic path (`' located'` 0.46) but never resolves; ends on `' located'`, grasping at `' Z'`/`' Q'` from the prompt |
| `"He picked up the"` | 4.19 @ L12 | Stays high; settles on plausible open-ended `' whole'`/`' entire'`/`' nearest'` |

**Early support for H1:** the known fact shows a sharp mid-network entropy collapse (a retrieval
event at L18); the unknown entity shows none. The *shape* differs, not just the level.

**And a clean motivation for the whole project:** Zqthar (a knowledge gap) and "picked up the"
(genuine ambiguity) both show **high total entropy**. Plain entropy — i.e. what TriLens measures —
**cannot tell them apart.** Separating those two is exactly what the epistemic/aleatoric split is
supposed to add. This is the paper's motivating figure, observed on day one.

**Incidental observation:** entropy *rises* again at L23–24 for the France prompt (1.58 → 4.50) and
`' Paris'` falls to 0.19 — late layers hedge. Worth revisiting; may interact with the ECD/LID
distinction.

### Next

- Step 2 (ridge lens) needs a corpus pass — cheap on CPU for 410m, or GPU when the box frees up.
- Re-check GPU availability before any CUDA work.

---

## 2026-07-26 — Programme scoped; literature audit; docs 01–07 written

### Environment measured

- DGX Spark, single **NVIDIA GB10**, 121 GB unified memory (~109 GB free), 20 CPU cores,
  driver 580.95.05 / CUDA 13.0.
- **Disk: 916 GB total, 153 GB free (83% used)** — identified as the binding constraint, not compute.
  This drove the decision to stream sufficient statistics rather than cache activations
  (`05-compute-and-infra.md`).
- Neighbouring job present and **must not be disturbed**: PID 181456,
  `mechint-safety-intro-workshop/.venv`, ~3.1 GB GPU. Shared-machine rules written into `05`.
- System Python has **no** ML packages; other projects use per-project venvs. Working venvs exist at
  `TransformerLens/.venv`, `mechint-safety-intro-workshop/.venv`, `vllm_tests/.venv` — these are the
  reference for a known-good `aarch64` + `sm_121` torch build (risk R8).
- HF cache 173 GB, already containing `Qwen3-0.6B-Base`, `Qwen3-1.7B-Base`, `pythia-{14m,70m}`,
  `swiss-ai/Apertus-8B`, `gemma-3-{4b,12b}`, `gpt-oss-20b`, and
  **`bluelightai/clt-qwen3-0.6b-base-20k`** (a cross-layer transcoder for the Phase-0 debug model —
  which is why D1 is ranked first among speculative directions).

### Literature audit

Nearest neighbours identified and characterised in `01-related-work-and-novelty.md`. Verification
status is tracked per paper there (`[READ]` / `[ABS]` / `[SNIP]`), and **seven near-neighbours remain
unread** — novelty claims are provisional until §7's checklist is cleared.

### ⚠ Methodological incident — automated summaries are not evidence

An automated page-summary of **arXiv 2510.04108** (*Can Linear Probes Measure LLM Uncertainty?*)
reported that the paper:

- decomposes epistemic vs aleatoric uncertainty — **false**;
- is used at inference time for calibration and abstention — **false**;
- applies a posterior "per-layer across all layers" as a lens — **misleading** (it never projects to
  the vocabulary).

Reading the PDF in full contradicted all three. The paper fits *class-conditional* Bayesian ridge
models on activation-to-activation maps, requires correctness labels, computes no decomposition, and
reports AUROC with post-hoc isotonic ECE only.

Had the summary been trusted, the entire programme would have been abandoned as pre-empted — or
worse, submitted with a false novelty claim.

**Standing rule for this project: no paper may be cited as prior art on the basis of a summary. Full
text, or mark it `[SNIP]` and treat the claim as unverified.**

### Key findings

1. **The name "Bayesian Linear Lens" is taken** (Dakhmouche, Letellier & Gorji, NeurIPS 2025
   workshop). The *method* is not — see the comparison table in `01` §1.
2. **The tuned lens translator is a point estimate.** No published work places a posterior on it.
   This is the gap the programme occupies.
3. **TriLens** (2606.01033, June 2026) computes per-layer logit-lens *entropy* = total uncertainty.
   Structurally cannot see an epistemic/aleatoric dissociation, and points the wrong way on
   confidently-wrong outputs. Closest competitor; most important baseline.
4. **Bayesian Geometry of Transformer Attention** (2512.22471) establishes the residual stream as a
   belief substrate but only in toy models with analytic posteriors, and explicitly leaves the
   connection to real LLMs open. S2 (knowledge implantation) is designed to be the LLM-scale version
   of their "Bayesian wind tunnel".
5. **DoLa** (2309.03883) is the closest inference-time prior art; it *sharpens* by contrasting two
   point estimates, whereas epistemic shrinkage *softens where evidence is weak*. Complementary, but
   must be differentiated explicitly in the paper's §2.
6. The field's deepest weakness is using **answer correctness as a proxy for epistemic uncertainty**,
   which is circular. Replacing that proxy (S1/S2) is where the durable contribution lies.

### Decisions taken

| # | Decision | Rationale |
|---|---|---|
| D-01 | Publish under **"Posterior Lens"**, not "Bayesian Lens" | Name collision with 2510.04108; repo name retained for continuity |
| D-02 | **Lead with N3 (the Δ phenomenon) + N4 (grounding)**, not N1/N2 | Constructions are replicable in a month; a validated phenomenon with a ground-truth anchor is durable |
| D-03 | Do **not** structure the programme around a leaderboard delta | LLM UQ is saturated in 2026; +2 AUROC is not a contribution. Guards against metric-fishing (R5) |
| D-04 | **Never store activations**; stream `XᵀX`, `Xᵀy` | Disk is the constraint; exact for closed-form lenses; makes a K=32 bootstrap ensemble ≈ the cost of one fit |
| D-05 | Bootstrap ensemble (P1) first, variational LoRA-lens (P2) as the workhorse | P1 has no approximation to defend, so it anchors the fancier posteriors |
| D-06 | State the lens-vs-model caveat (R2) **in the README**, not buried | It is the first thing a reviewer attacks; pre-committing to the fallback claim prevents overclaiming later |
| D-07 | Pre-register kill criteria with decision gates G0–G5 | Prevents post-hoc rationalisation; G1/G2 are cheap and scheduled early by design |
| D-08 | Ship a workshop paper after Phase 3 | The 2026 lens/UQ space produces near-neighbours monthly (R4) |
| D-09 | Prefer `nnsight`/forward hooks over heavyweight interp frameworks | Only residual-stream reads are needed; minimises `aarch64`+Blackwell dependency risk (R8) |

### Open at end of session

- Seven `[SNIP]` papers unread (`01` §7). **Highest contamination risk: TriLens 2606.01033 and
  effective-rank UQ 2510.08389.**
- Laplace-bridge formula recorded from recollection; **must be checked against Hobbhahn et al. before
  implementation** (`02-method.md` §5).
- No code written. Phase 0 not started.
- Torch on `aarch64`/`sm_121` not yet validated — the most likely Phase-0 blocker.

---

## Template for future entries

```
## YYYY-MM-DD — <short title>

### What was done
### Results (with seeds, configs, commit hash)
### What it means for H0–H6 / gates G0–G5
### Decisions taken
### Open questions
```
