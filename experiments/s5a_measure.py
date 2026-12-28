"""S5a, measurement pass — does lens disagreement fall when the model is told the fact?

S1 used how often a subject appears in pretraining as a stand-in for what the model
knows, and pythia-410m knew 7% of those facts. This test sets the knowledge instead
of estimating it: epistemic uncertainty is the part that information removes, so a
measure of it should fall when the answer is put in the prompt. It is the
one-statement case of docs/04 S5 (in-context posterior contraction), on the S1
facts, with the Phase A lens unchanged.

For every fact f of results/phaseA/s1_facts.json:

    alone   "<prompt f>"                               measured in S1; not re-run
    told    "<statement f> <prompt f>"
    other   "<statement g> <prompt f>"                 g: another fact, same relation

    statement(f) = prompt(f) + " " + object(f) + "."
    e.g. told   "The capital of Plaza is Guarenas. The capital of Plaza is"
         other  "The capital of <another place> is <its capital>. The capital of Plaza is"

``other`` has the same form, the same template words and, where possible, the same
number of tokens as ``told``; it differs only in being about another subject. g is
drawn at random (seed 0) among the facts of f's relation whose statement has the
same number of tokens as f's, or the nearest number if there is none, excluding
any g that could give the answer away: same subject, f's subject or an accepted
answer of f occurring as whole words in g's statement, or g's object starting with
the same token as an accepted answer of f.

The lens ensemble is read at the last token of the prompt (primary) and at the last
token of the subject in the question (secondary), every layer, with the measures of
S0 and S1 and the leverage of the state. Per prompt: the model's output entropy,
log p of the object's first token, and whether an 8-token greedy continuation
contains an accepted answer. CPU only; activations are held in memory only (D-04).

PRE-REGISTERED READING (fixed 2026-11-11, before any of these prompts was run
through the model or the lens; experiments/s5a_analysis.py applies it)
------------------------------------------------------------------------------
Unit: one fact, measured under ``told`` and under ``other``. Layers of interest:
8-20. Measures: U_epi, U_epi/U_tot, D_h, D_z; U_ale is reported beside them.
Intervals: 95%, 1000 resamples of facts drawn inside each relation, ranks held
fixed (as in S0 and S1). A fact with a sink token at the read position in either
condition is dropped.

  R1   paired, nothing held fixed. Matched-pairs rank-biserial correlation of
       (told - other): the signed share of the rank mass, -1 if every fact is lower
       when told, +1 if every fact is higher.
  R2   lens entropy held fixed. The two conditions pooled (two rows per fact);
       within-relation Spearman of the measure with the condition (told = 1,
       other = 0) after both are regressed on a cubic polynomial of the
       within-relation rank of U_ale at the same layer and position. Cubic, not
       linear as in S1, because U_ale is expected to differ strongly between the
       conditions.
  R3   dose (secondary). Across facts, within relation: Spearman of (told - other)
       in the measure with (told - other) in log p(object's first token), given
       (told - other) in U_ale.

  Label per measure: "falls" if the statistic is <= -0.10 with the interval below
  zero at 7 or more of the 13 layers; "rises" for >= +0.10 with the interval above
  zero; "weakly falls" / "weakly rises" for the same at 0.05; otherwise "nothing".

  Check    The test is informative only if the model uses the statement: under
           ``told`` the greedy continuation contains an accepted answer for at
           least 50% of facts, and R1 for log p(object's first token) is >= +0.5
           with the interval above zero.
  Verdict  at the last token of the prompt:
             SUPPORTED  the Check holds and at least three of the four measures
                        fall under R2
             REVERSED   the Check holds and at least three rise under R2
             NEITHER    otherwise
  Trivial pass  Report R1 for U_epi (nats) and U_ale side by side. Being told the
           answer sharpens the prediction, so both are expected to fall whether or
           not U_epi means anything; that is why the verdict is read under R2.

Declared secondary, same labels: R2 with leverage also held fixed; R2 with the
model's own output entropy also held fixed; the subject position; the pairs whose
two prompts have exactly the same number of tokens; ``other`` against ``alone``
(what a sentence of the same form does without the fact).

What each account predicts. Epistemic: the measures fall under R2 and R3 is
negative. Readability / commitment (S0, A2 of docs/11): they rise or do nothing
under R2, because disagreement was highest where the model is confident.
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
import re
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bayeslens.hooks import ResidualTap
from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.probe import Decoder
from bayeslens.stats import ChunkStore, sink_mask, with_intercept
from s0_measure import LAYER_KEYS, entropy, log, read_layer
from s1_measure import subject_span

CONDS = ("told", "other")
POSITIONS = ("subject", "final")


def statement(f):
    return f["prompt"] + " " + f["obj"].strip().rstrip(".") + "."


def pair_fillers(facts, tok, seed=0):
    """For every fact, the index of the fact whose statement precedes it under ``other``."""
    first = lambda s: tok(" " + s.strip(), add_special_tokens=False)["input_ids"][0]
    st = [statement(f) for f in facts]
    low = [s.lower() for s in st]
    inside = lambda words, text: re.search(r"(?<!\w)" + re.escape(words.lower()) + r"(?!\w)", text)
    n_tok = np.array([len(tok(s, add_special_tokens=False)["input_ids"]) for s in st])
    subj = [f["subj"].strip().lower() for f in facts]
    obj_first = [first(f["obj"]) for f in facts]
    ans_first = [{first(a) for a in f["answers"] if a.strip()} for f in facts]
    by_rel = {}
    for i, f in enumerate(facts):
        by_rel.setdefault(f["prop"], []).append(i)
    rng = np.random.default_rng(seed)
    filler = np.full(len(facts), -1)
    for i, f in enumerate(facts):
        ok = [j for j in by_rel[f["prop"]]
              if subj[j] != subj[i] and not inside(subj[i], low[j])
              and obj_first[j] not in ans_first[i]
              and not any(inside(a, low[j]) for a in f["answers"] if a.strip())]
        assert ok, f"no admissible other fact for {f['prompt']!r}"
        gap = np.abs(n_tok[ok] - n_tok[i])
        best = [j for j, g in zip(ok, gap) if g == gap.min()]
        filler[i] = best[rng.integers(len(best))]
    return st, n_tok, filler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--facts", default="results/phaseA/s1_facts.json")
    ap.add_argument("--lens", default="results/phaseA/lens_K16_m32_seed0.pt")
    ap.add_argument("--stats", default="results/phaseA/stats")
    ap.add_argument("--out", default="revision_results/scoring/s5a_measures.npz")
    ap.add_argument("--limit", type=int, default=None, help="first N facts only (smoke test)")
    ap.add_argument("--pairs-only", action="store_true", help="print the pairing and stop")
    ap.add_argument("--new-tokens", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--revision", default=None)
    args = ap.parse_args()
    revision = pinned_revision(args.model, args.revision)
    if Path(args.out).exists():
        raise SystemExit("Output exists; choose a fresh --out; archived measurements must not be overwritten.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    log(f"script sha256 {hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:16]}")

    spec = json.load(open(args.facts))
    facts = spec["facts"]
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    st, st_tok, filler = pair_fillers(facts, tok, args.seed)
    gap = np.abs(st_tok[filler] - st_tok)
    reuse = np.bincount(filler, minlength=len(facts))
    log(f"pairing: {len(facts)} facts; statements of equal length for "
        f"{100 * (gap == 0).mean():.1f}%, one token apart for {100 * (gap == 1).mean():.1f}%, "
        f"largest gap {int(gap.max())}; a fact serves as the other statement at most "
        f"{int(reuse.max())} times, {int((reuse > 0).sum())} facts serve at least once")
    for i in (0, len(facts) // 2, len(facts) - 1):
        log(f"  told : {st[i]} {facts[i]['prompt']}")
        log(f"  other: {st[filler[i]]} {facts[i]['prompt']}")
    if args.pairs_only:
        return
    facts = facts[: args.limit]
    n = len(facts)

    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=torch.float32).eval()
    dec = Decoder(model)
    lens = LensEnsemble.load(args.lens)
    validate_lens_revision(lens.meta, args.model, revision)
    n_layers = lens.n_layers

    # ---- 1. one forward pass per prompt; keep the two read positions ------------
    h_all = torch.empty(n_layers + 1, 2, 2, n, model.config.hidden_size)   # [L+1, cond, pos, n, d]
    y = torch.empty(2, 2, n, dtype=torch.long)
    cols = {k: np.zeros((2, n)) for k in (
        "model_ent", "logp_obj", "logp_any", "rank_obj", "correct", "correct_legacy", "correct_strict", "correct_strict_article", "n_prompt_tok", "n_question_tok",
        "pos_subject", "sink_subject", "sink_final")}
    prompts, generations, t0 = [[], []], [[], []], time.time()
    first = lambda s: tok(" " + s.strip(), add_special_tokens=False)["input_ids"][0]
    for i, f in enumerate(facts):
        subj = f["subj"].strip()
        gold = first(f["obj"])
        for c, pre in enumerate((st[i], st[filler[i]])):
            full = pre + " " + f["prompt"]
            a = len(pre) + 1 + len(spec["templates"][f["prop"]].split("{s}")[0])
            assert full[a : a + len(subj)] == subj
            enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
            ids = torch.tensor(enc["input_ids"])
            span = subject_span(enc["offset_mapping"], a, a + len(subj))
            ps, pf = span[-1], len(ids) - 1
            assert ps < pf

            with torch.no_grad(), ResidualTap(model) as tap:
                logits = model(input_ids=ids[None]).logits[0]
                h = tap.stacked()                                        # [L+1, 1, T, d]
            sink = sink_mask(h, lens.medians.float())[0]
            h_all[:, c, 0, i], h_all[:, c, 1, i] = h[:, 0, ps], h[:, 0, pf]
            lp = logits[pf].double().log_softmax(-1)
            if i == 0 and c == 0:                                        # decoder == model head?
                err = float((dec.logp(h[-1, 0, pf].double()) - lp).abs().max())
                assert err < 1e-3, f"float64 decoder disagrees with the model head: {err:.2e}"
                log(f"float64 decoder vs model head: max |Δ log p| = {err:.1e}")
            y[c, 0, i], y[c, 1, i] = ids[ps + 1], gold
            with torch.no_grad():
                out = model.generate(ids[None], max_new_tokens=args.new_tokens, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            text = tok.decode(out[0, len(ids):])
            prompts[c].append(full)
            generations[c].append(text)
            row = dict(
                model_ent=float(entropy(lp.exp(), lp)), logp_obj=float(lp[gold]),
                logp_any=max(float(lp[first(ans)]) for ans in f["answers"] if ans.strip()),
                rank_obj=int((lp > lp[gold]).sum()),
                correct=float(score(f["answers"], text)),
                correct_legacy=float(legacy_substring(f["answers"], text)),
                correct_strict=float(score(f["answers"], text, "strict")),
                correct_strict_article=float(score(f["answers"], text, "strict_article")),
                n_prompt_tok=len(ids),
                n_question_tok=len(ids) - len(tok(pre, add_special_tokens=False)["input_ids"]),
                pos_subject=ps, sink_subject=float(sink[ps]), sink_final=float(sink[pf]))
            for k, v in row.items():
                cols[k][c, i] = v
        if (i + 1) % 125 == 0:
            log(f"forward: {i + 1}/{n} facts, {time.time() - t0:.0f}s")
    log(f"forward pass done: {2 * n} prompts in {time.time() - t0:.0f}s; continuation contains an "
        f"accepted answer for {100 * cols['correct'][0].mean():.1f}% when told, "
        f"{100 * cols['correct'][1].mean():.1f}% after another fact; sink at subject "
        f"{int(cols['sink_subject'].sum())}, at final {int(cols['sink_final'].sum())}; prompts of "
        f"equal length for {100 * (cols['n_prompt_tok'][0] == cols['n_prompt_tok'][1]).mean():.1f}%")

    # ---- 2. lens measures, both conditions, both positions, every layer --------
    store = ChunkStore(args.stats)
    lam_rel = lens.meta["lam_rel"]
    out = {k: np.zeros((2, 2, n_layers, n)) for k in LAYER_KEYS + ("leverage",)}
    t0 = time.time()
    for layer in range(n_layers):
        xtx = store.layer(layer)[0].sum(0)                               # [d+1, d+1] float64
        d = xtx.shape[0] - 1
        reg = torch.zeros(d + 1, dtype=torch.float64)
        reg[:d] = lam_rel * torch.diagonal(xtx)[:d].mean()               # as in ridge_solve
        g = torch.linalg.inv(xtx + torch.diag(reg))
        for c in range(2):
            for p in range(2):
                x = with_intercept(h_all[layer, c, p].double())
                out["leverage"][c, p, layer] = torch.einsum("np,pq,nq->n", x, g, x).numpy()
                rows = {k: [] for k in LAYER_KEYS}
                for s in range(0, n, args.batch):
                    sl = slice(s, s + args.batch)
                    h_last = h_all[-1, c, p, sl].double()
                    r = read_layer(lens, dec, h_all[layer, c, p, sl].double(), h_last,
                                   dec.logp(h_last), y[c, p, sl], layer, check=(s == 0))
                    for k in LAYER_KEYS:
                        rows[k].append(r[k].numpy())
                for k in LAYER_KEYS:
                    out[k][c, p, layer] = np.concatenate(rows[k])
        rate = (time.time() - t0) / (layer + 1)
        log(f"layer {layer}: {rate:.0f}s/layer, ~{rate * (n_layers - layer - 1) / 60:.0f} min left")

    np.savez_compressed(
        args.out, conds=np.array(CONDS), positions=np.array(POSITIONS),
        ids=np.array([f["id"] for f in facts]),
        other_ids=np.array([spec["facts"][j]["id"] for j in filler[:n]]),
        statement_tok=st_tok[:n], other_statement_tok=st_tok[filler[:n]],
        prompts=np.array(prompts), generations=np.array(generations), **cols, **out,
        config=json.dumps(dict(revision=revision, scoring_policy="lexical-v1", historical_spec_only=True, model=args.model, facts=args.facts, lens=args.lens, n=n,
                               seed=args.seed, new_tokens=args.new_tokens, lens_meta=lens.meta)))
    log(f"written {args.out}")


if __name__ == "__main__":
    main()
