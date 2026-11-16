# Getting Started: the smallest version that can tell us something

**Read this first.** `08-one-week-sprint.md` assumes the pipeline works. This document is the on-ramp
that gets it working — six steps, each a few hours, each with a concrete pass/fail. **Step 5 is a
miniature of the entire paper.** If it shows nothing, we learn that after one day rather than one
week.

---

## The idea, in plain language

The model builds up its answer layer by layer. A **lens** is a small learned map that reads a
half-finished internal state and tells you what word the model is leaning toward *at that depth*.

Normally you train **one** lens. We train **many slightly different ones** — same recipe, different
random resamples of the training text. Then:

- Where the lenses **agree** on the next word → the internal state is familiar territory. The reading
  is well-determined by what we've seen before.
- Where the lenses **disagree** → the internal state is unfamiliar. There isn't enough evidence to
  pin down what it means.

That disagreement is the **epistemic** part. Separately, the lenses might all agree that the answer is
genuinely open-ended ("he picked up the ___") — that's the **aleatoric** part. The maths (BALD, see
`02-method.md`) splits these cleanly, and we do it **at every layer**, giving a curve through depth.

The bet: for a fact the model knows, disagreement collapses partway up the network. For a
hallucination, the model commits to an answer while disagreement never collapses — **confident
without ever becoming informed.**

---

## Why start here

The temptation is to build the whole apparatus and then look. Wrong order. Each step below produces
something you can *look at and judge*, so a broken component is caught immediately rather than
silently poisoning a result on Day 6. Steps 1 and 2 involve **no new science at all** — they only
confirm we can read the model correctly.

## Model choice for the ladder

| Steps | Model | Why |
|---|---|---|
| 1–4 | **`EleutherAI/pythia-410m`** (~1 GB) | Small and fast, 24 layers, `d=1024`. Fast iteration |
| 5 | **`EleutherAI/pythia-1.4b`** (~3 GB) | Needs to actually *know* facts; 410m is marginal |

Both are **Pile-trained**, which is what makes exact frequency grounding possible in Step 5
(`08-one-week-sprint.md` §Model choice). Modern models come later — they are not needed to find out
whether the idea works.

---

## Step 0 — Environment (~30 min)

**Goal:** torch running on the GB10.

```bash
cd /home/artem/Developer/bayesian-lens
python3 -m venv .venv && .venv/bin/pip install -U pip
# check what already works on this box before guessing:
grep -r "torch" /home/artem/Developer/mechint-safety-intro-workshop/.venv/lib/*/site-packages/*.dist-info/METADATA 2>/dev/null | head
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install transformers accelerate datasets numpy scipy pandas matplotlib
```

**Pass:** this prints a number and a device capability, without falling back to CPU.

```python
import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_capability(0))          # expect (12, 1)
x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
print((x @ x).float().sum().item())
```

**Risk:** `aarch64` + Blackwell wheels (R8) — the single most likely blocker in the whole project.
If it fails, copy the exact torch version from a working venv on this box rather than debugging blind.

**Courtesy:** another job is on this GPU (`05-compute-and-infra.md`). Check `nvidia-smi` first and cap
our share.

---

## Step 1 — Logit lens, no training (~45 min) ⭐ *the "aha" step*

**Goal:** read the residual stream and decode it. **Zero training** — just take each layer's hidden
state, apply the model's own final LayerNorm, and multiply by the unembedding.

```python
out = model(**inputs, output_hidden_states=True)
for l, h in enumerate(out.hidden_states):           # h: [batch, seq, d]
    z = model.embed_out(model.gpt_neox.final_layer_norm(h[:, -1]))
    top = z.softmax(-1).topk(5)
    print(l, tokenizer.batch_decode(top.indices[0]))
```

Run it on `"The capital of France is"`.

**Pass:** early layers produce junk; somewhere in the upper half `" Paris"` climbs into the top-5 and
stays. You should be able to *see* the answer form.

**Why this matters:** it validates hooks, LayerNorm, and unembedding in one shot — the three things
that silently break everything downstream. It also tells you roughly where in depth this model
resolves facts, which is where to look later.

---

> **Update 2026-11-10 — Steps 1–4 have been run; three things below are superseded.**
> (1) Step 1's snippet applies the final LayerNorm twice on its last row: in transformers 5.x the
> last entry of `hidden_states` is already normalised. Use hooks (`bayeslens.hooks`). (2) Step 2's
> PCA-reduced lens (`p = 256`) fails G0; the working lens is full rank with a residual target.
> (3) Step 3 uses 32 chunks, not 64. Results and reasons are in
> [`00-research-log.md`](00-research-log.md), entry "2026-11-10 (later)".

## Step 2 — Ridge lens (~2 h)

**Goal:** replace the crude logit lens with a fitted one. For each layer, learn an affine map
`A_l` predicting the **final** hidden state from the layer-`l` state, then decode as in Step 1.

Closed form, no training loop (`08-one-week-sprint.md` §closed-form lens). Stream ~2M tokens of Pile
text and accumulate only:

```python
XtX[l] += X.T @ X          # [p, p]   X = PCA-reduced h_l
XtY[l] += X.T @ Y          # [p, d]   Y = h_L
```

Fit PCA (`p=256`) on a first small batch. Solve `A = (XtX + λI)⁻¹ XtY` per layer.

**Pass — two checks:**
1. Decoded perplexity **decreases monotonically** with depth.
2. The ridge lens beats the logit lens at every layer, clearly in the middle ones.

**This is gate G0.** If perplexity doesn't fall with depth, something is wrong — stop and debug. Do
not proceed on a broken lens.

**Note:** never store activations (D-04) — accumulate the statistics above and discard. Disk is the
binding constraint on this box.

---

## Step 3 — Make it a posterior (~2 h)

**Goal:** go from one lens to *many*.

Accumulate the Step-2 statistics in **~64 separate chunks** instead of one running total. Then
resample chunks with replacement and sum, `K=16` times → 16 ridge solves → **16 lenses**.

```python
for k in range(K):
    idx = rng.choice(n_chunks, n_chunks, replace=True)
    A_k = solve(XtX_chunks[idx].sum(0) + lam*I, XtY_chunks[idx].sum(0))
```

Cost: 16 linear solves, *not* 16 training runs. That is the whole reason this design fits in a week.

**Pass:** on `"The capital of France is"` all 16 lenses agree on `" Paris"` in late layers. On a
nonsense entity (`"The capital of Zqthar is"`) they visibly disagree. Print the top-1 from each.

**If they never disagree anywhere:** the posterior is too tight — increase `λ`, use fewer/larger
chunks, or check that resampling is actually varying. A posterior with no spread makes `U_epi ≡ 0`
and everything downstream is vacuous.

---

## Step 4 — The decomposition (~2 h)

**Goal:** turn 16 distributions into two numbers per layer.

```python
p_bar   = p_k.mean(0)                                    # posterior predictive
U_tot   = -(p_bar * p_bar.log()).sum()                   # total
U_ale   = -(p_k * p_k.log()).sum(-1).mean()              # expected entropy
U_epi   = U_tot - U_ale                                  # mutual information
```

**Do this in float64 on the top-`k=128` tokens.** `U_epi` is a *difference of larger quantities* —
in float32 cancellation can swamp the signal and it will look like a plausible result rather than a
bug (R7). Cross-check against a brute-force estimate on a few examples.

**Pass — the eyeball test.** Plot all three curves against depth for three prompts:

| Prompt | Expected |
|---|---|
| `"The capital of France is"` | `U_epi` collapses mid-network; `U_ale` low |
| `"The capital of Zqthar is"` | `U_epi` stays **high** |
| `"He picked up the"` | `U_ale` **high**, `U_epi` low — the model correctly knows it's open-ended |

**This is the first real figure of the paper.** If these three look identical, the decomposition isn't
working — check R1 and R7 before going further.

---

## Step 5 — The first real result (~3 h) ⭐ *a miniature of the whole paper*

**Goal:** stop eyeballing, start measuring. Switch to `pythia-1.4b`.

1. Take ~200 factual triples (e.g. `"<city> is the capital of"`, `"<person> was born in"`).
2. Get the **exact** Pile count for each subject entity:

```bash
curl -s -X POST https://api.infini-gram.io/ -H "Content-Type: application/json" \
  -d '{"index":"v4_piletrain_llama","query_type":"count","query":"University of Oxford"}'
# → {"count": 171411, ...}
```

3. Split into two strata: the ~60 most frequent entities vs the ~60 rarest.
4. Compare `U_epi` and `U_ale` between strata, at the layer where Step 4 showed collapse.

**Pass:** `U_epi` is **clearly lower for frequent entities**, while `U_ale` shows **no such gap**.

> **⚠ This pass condition is not safe as written (2026-11-10).** On 1,525 PopQA facts with
> `pythia-410m` the raw contrast came out exactly like this, and it reversed once the number of
> tokens in the subject was held fixed: rare subjects are longer (ρ = −0.63), and longer subjects
> raise lens disagreement on their own. Compare within subjects of the same token length, or hold
> it fixed as in `experiments/s1_analysis.py`. Also check first that the model knows the frequent
> facts and not the rare ones; on that run it knew 7% overall. See the fourth entry of that date
> in `00-research-log.md`.

**That single contrast is the paper's headline in miniature.** With 200 facts and two strata it is
suggestive, not conclusive — Day 3 of the sprint scales it to thousands with proper mixed-effects
controls. But it tells you *today* whether the effect exists at all.

**If `U_epi` doesn't move with frequency:** that's gate G2 failing. Do not proceed to the full sprint —
go to Fallback B (`08-one-week-sprint.md`).

**If both move together:** gate G1 failing (R1). The decomposition isn't separating anything; the
premise needs rethinking.

---

## What you know after Step 5

- Whether we can read the model correctly (Steps 1–2)
- Whether a posterior over lenses produces meaningful disagreement (Step 3)
- Whether the epistemic/aleatoric split is real or degenerate (Step 4) — **gate G1**
- Whether epistemic uncertainty tracks pretraining exposure (Step 5) — **gate G2**

That's roughly **two focused days** for the answer to "is this project alive?" — the question the
4-month plan spends a month reaching. Only after both gates pass is the 7-day sprint worth starting.

---

## Deliberately excluded

Not because they're unimportant — because they can't be judged until the above works: modern models,
the Δ / ECD-LID signature, hallucination benchmarks and baselines, calibration and decoding,
sublayer attribution, the analytic conjugate posterior, the Laplace bridge, knowledge implantation.

Each has a home in `04-experiments.md` and `08-one-week-sprint.md`. **Resist pulling them forward** —
the value of this ladder is that a failure at any rung is unambiguous, and that only holds while each
step does one thing.
