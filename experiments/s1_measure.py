"""S1 / gate G2, measurement pass — does lens disagreement track how often a fact's
subject appeared in pretraining?

docs/04 S1 and docs/09 Step 5, run on pythia-410m (the model the lens exists for;
Step 5 names pythia-1.4b). For every fact written by experiments/s1_facts.py the
cloze prompt is run once and the lens ensemble is read at two positions:

    position 0   the last token of the subject
    position 1   the last token of the prompt, where the object is predicted

At each position and every lens layer it records the same measures as S0
(s0_measure.read_layer: U_tot, U_ale, U_epi, D_h, D_z, lens reading error, ...)
plus the leverage of the state under the lens's own fitting statistics,
x̃ᵀ(X̃ᵀX̃ + λI)⁻¹x̃. Per fact it records what the model itself does: output entropy,
log-probability of the object's first token, and whether an 8-token greedy
continuation contains one of PopQA's accepted answers.

CPU only; activations are held in memory only (D-04).

PRE-REGISTERED READING (fixed 2026-11-10, before any of these prompts was run
through the model or the lens; experiments/s1_analysis.py applies it)
------------------------------------------------------------------------------
Unit: one fact (one subject). Layers of interest: 8-20, as in S0.
Frequency F = log10(1 + count_s), the subject's exact-match count in the Pile.
Primary read position: the last token of the prompt. The token being read there
is the same for every fact of a relation, so the token-rarity effect S0 found at
shallow layers cannot act on it directly. Secondary: the last subject token.

All correlations are Spearman within relation (ranks are taken inside each
relation, then pooled), with 95% intervals from 1000 resamples of facts.
"Given C": both sides are first regressed on the within-relation ranks of C.

  K1   subject-token rarity: number of subject tokens; mean and minimum over the
       subject's tokens of log(1 + count of that token in the documents the lens
       was fitted on). At the subject position, also that quantity for the token
       being read.
  K2   K1 + U_ale at the same layer and position.

  A measure "tracks frequency" if its partial ρ with F is ≤ -0.10 (the epistemic
  sign: more exposure, less disagreement) with the interval excluding zero at half
  or more of the layers of interest (7 of 13). "Reversed": the same at ≥ +0.10.
  "Weak" / "weakly reversed": the same at 0.05. Otherwise "nothing".

  Check  The test is informative only if F relates to what the model knows: the
         within-relation Spearman of F with log p(first token of the object) at
         the final position is positive with the interval excluding zero.
  G2     docs/07: "U_epi tracks frequency, U_ale does not". PASS if U_epi tracks
         frequency given K1 at the final position and U_ale does not track it in
         either direction.
  G2′    The reading that matters after S0, because knowing a fact also sharpens
         the prediction. With U_ale held fixed as well (K2), at least three of
         the four measures (U_epi, U_epi/U_tot, D_h, D_z) track frequency at the
         final position. "Reversed" if at least three are reversed.
  Trivial pass  At the subject position, report the raw and the K1-controlled
         association side by side. S0 predicts a raw negative association at
         shallow layers that K1 removes.

Declared secondary, same rules: F2 = log10(1 + count_so), subject and object
co-occurring, the frequency docs/04 S1 asks for; F3 = log10 of PopQA's Wikipedia
page views; K3 = K2 + the model's own output entropy; K4 = K1 + leverage at the
same layer and position (control C4: is the disagreement more than "this state is
unusual for the lens"?).

What each account predicts. Epistemic: negative at the final position, surviving
K1 and K2. Readability (S0): nothing or positive at the final position; negative
at the subject position at shallow layers, removed by K1 or K4.
"""

from __future__ import annotations

# SCORING REVISION: historical docstring above is retained as archival specification.
# New runs use punctuation-safe lexical matching and separate legacy/strict labels.
# Defaults target revision_results/scoring/, leaving phaseA artifacts untouched.
from pathlib import Path
from bayeslens.provenance import pinned_revision, validate_lens_revision
from bayeslens.scoring import (score, matched_answers, lexical_match, legacy_substring, legacy_whole_words)

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bayeslens.hooks import ResidualTap
from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.probe import Decoder
from bayeslens.stats import ChunkStore, sink_mask, with_intercept
from s0_measure import LAYER_KEYS, entropy, log, read_layer

POSITIONS = ("subject", "final")


def subject_span(offsets, a, b):
    """Indices of the tokens that overlap characters [a, b)."""
    idx = [i for i, (s, e) in enumerate(offsets) if s < b and e > a]
    assert idx and idx == list(range(idx[0], idx[-1] + 1)), "subject tokens are not contiguous"
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--facts", default="results/phaseA/s1_facts.json")
    ap.add_argument("--lens", default="results/phaseA/lens_K16_m32_seed0.pt")
    ap.add_argument("--stats", default="results/phaseA/stats")
    ap.add_argument("--token-counts", default="results/phaseA/token_counts_fit_docs.npy")
    ap.add_argument("--out", default="revision_results/scoring/s1_measures.npz")
    ap.add_argument("--limit", type=int, default=None, help="first N facts only (smoke test)")
    ap.add_argument("--new-tokens", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--revision", default=None)
    args = ap.parse_args()
    revision = pinned_revision(args.model, args.revision)
    if Path(args.out).exists():
        raise SystemExit("Output exists; choose a fresh --out; archived measurements must not be overwritten.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    log(f"script sha256 {hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:16]}")

    spec = json.load(open(args.facts))
    facts = spec["facts"][: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=torch.float32).eval()
    dec = Decoder(model)
    lens = LensEnsemble.load(args.lens)
    validate_lens_revision(lens.meta, args.model, revision)
    n_layers, n = lens.n_layers, len(facts)
    tok_logfreq = np.log1p(np.load(args.token_counts).astype(np.float64))

    # ---- 1. one forward pass per prompt; keep the two read positions ------------
    h_all = torch.empty(n_layers + 1, 2, n, model.config.hidden_size)
    y = torch.empty(2, n, dtype=torch.long)
    cols = {k: np.zeros(n) for k in (
        "model_ent", "logp_obj", "logp_any", "rank_obj", "correct", "correct_legacy", "correct_strict", "correct_strict_article", "n_subj_tok", "n_prompt_tok",
        "pos_subject", "subj_logfreq_mean", "subj_logfreq_min", "subj_logfreq_last",
        "sink_subject", "sink_final")}
    generations, t0 = [], time.time()
    for i, f in enumerate(facts):
        prompt, subj = f["prompt"], f["subj"].strip()
        a = len(spec["templates"][f["prop"]].split("{s}")[0])
        assert prompt[a : a + len(subj)] == subj
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor(enc["input_ids"])
        span = subject_span(enc["offset_mapping"], a, a + len(subj))
        ps, pf = span[-1], len(ids) - 1
        assert 0 < span[0] and ps < pf, f"subject at the edge of the prompt: {prompt!r}"

        with torch.no_grad(), ResidualTap(model) as tap:
            logits = model(input_ids=ids[None]).logits[0]
            h = tap.stacked()                                            # [L+1, 1, T, d]
        sink = sink_mask(h, lens.medians.float())[0]
        h_all[:, 0, i], h_all[:, 1, i] = h[:, 0, ps], h[:, 0, pf]
        lp = logits[pf].double().log_softmax(-1)
        if i == 0:                                                       # decoder == model head?
            err = float((dec.logp(h[-1, 0, pf].double()) - lp).abs().max())
            assert err < 1e-3, f"float64 decoder disagrees with the model head: {err:.2e}"
            log(f"float64 decoder vs model head: max |Δ log p| = {err:.1e}")

        first = lambda s: tok(" " + s.strip(), add_special_tokens=False)["input_ids"][0]
        gold = first(f["obj"])
        y[0, i], y[1, i] = ids[ps + 1], gold
        with torch.no_grad():
            out = model.generate(ids[None], max_new_tokens=args.new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, len(ids):])
        generations.append(text)
        sf = tok_logfreq[ids[span].numpy()]
        row = dict(
            model_ent=float(entropy(lp.exp(), lp)), logp_obj=float(lp[gold]),
            logp_any=max(float(lp[first(ans)]) for ans in f["answers"] if ans.strip()),
            rank_obj=int((lp > lp[gold]).sum()),
            correct=float(score(f["answers"], text)),
                correct_legacy=float(legacy_substring(f["answers"], text)),
                correct_strict=float(score(f["answers"], text, "strict")),
                correct_strict_article=float(score(f["answers"], text, "strict_article")),
            n_subj_tok=len(span), n_prompt_tok=len(ids), pos_subject=ps,
            subj_logfreq_mean=sf.mean(), subj_logfreq_min=sf.min(), subj_logfreq_last=sf[-1],
            sink_subject=float(sink[ps]), sink_final=float(sink[pf]))
        for k, v in row.items():
            cols[k][i] = v
        if (i + 1) % 250 == 0:
            log(f"forward: {i + 1}/{n} prompts, {time.time() - t0:.0f}s")
    log(f"forward pass done: {n} prompts in {time.time() - t0:.0f}s; continuation contains an "
        f"accepted answer for {100 * cols['correct'].mean():.1f}%; object's first token is top-1 "
        f"for {100 * (cols['rank_obj'] == 0).mean():.1f}%; sink at subject "
        f"{int(cols['sink_subject'].sum())}, at final {int(cols['sink_final'].sum())}")

    # ---- 2. lens measures at both positions, every layer -----------------------
    store = ChunkStore(args.stats)
    lam_rel = lens.meta["lam_rel"]
    out = {k: np.zeros((2, n_layers, n)) for k in LAYER_KEYS + ("leverage",)}
    t0 = time.time()
    for layer in range(n_layers):
        xtx = store.layer(layer)[0].sum(0)                               # [d+1, d+1] float64
        d = xtx.shape[0] - 1
        reg = torch.zeros(d + 1, dtype=torch.float64)
        reg[:d] = lam_rel * torch.diagonal(xtx)[:d].mean()               # as in ridge_solve
        g = torch.linalg.inv(xtx + torch.diag(reg))
        for p in range(2):
            x = with_intercept(h_all[layer, p].double())
            out["leverage"][p, layer] = torch.einsum("np,pq,nq->n", x, g, x).numpy()
            rows = {k: [] for k in LAYER_KEYS}
            for s in range(0, n, args.batch):
                sl = slice(s, s + args.batch)
                h_last = h_all[-1, p, sl].double()
                r = read_layer(lens, dec, h_all[layer, p, sl].double(), h_last, dec.logp(h_last),
                               y[p, sl], layer, check=(s == 0))
                for k in LAYER_KEYS:
                    rows[k].append(r[k].numpy())
            for k in LAYER_KEYS:
                out[k][p, layer] = np.concatenate(rows[k])
        rate = (time.time() - t0) / (layer + 1)
        log(f"layer {layer}: {rate:.0f}s/layer, ~{rate * (n_layers - layer - 1) / 60:.0f} min left")

    np.savez_compressed(
        args.out, positions=np.array(POSITIONS), ids=np.array([f["id"] for f in facts]),
        generations=np.array(generations), **cols, **out,
        config=json.dumps(dict(revision=revision, scoring_policy="lexical-v1", historical_spec_only=True, model=args.model, facts=args.facts, lens=args.lens, n=n,
                               new_tokens=args.new_tokens, lens_meta=lens.meta)))
    log(f"written {args.out}")


if __name__ == "__main__":
    main()
