"""S5b, measurement pass — what in "being told the fact" moves lens disagreement?

S5a (third log entry of 2026-11-11): with the answer stated before the question, lens
disagreement at the last prompt token rose at layers 8-13 and fell from layer 16, and fell at
the subject token at every layer. That design could not say whether the cause was the supplied
statement, the repeated subject, the answer string being present, or the fact being true. S5b
repeats the comparison on facts no earlier experiment used and adds three controls.

SPEC AND RULE — fixed 2026-11-11 before any S5b prompt was built or run. The implementer must
not edit this docstring. The script prints the sha256 of this docstring when it starts.
Model EleutherAI/pythia-410m, CPU only, Phase A lens results/phaseA/lens_K16_m32_seed0.pt
unchanged, activations held in memory only (D-04). No text is generated.

Facts and partners
------------------
Candidates: results/phaseA/s5b_candidates.json (experiments/s5b_facts.py).
n(x) = number of tokens of " " + x with the model's tokenizer, no special tokens.
subject string s = subj.strip(); object string o = obj.strip().rstrip(".").
T(s) = the relation's template with s filled in.   statement(s, o) = T(s) + " " + o + "."
"occurs in" means: as whole words (not flanked by a \\w character), ignoring case.

For each relation in the order of the templates, walk its candidates in the stored order. A
candidate f becomes a fact if a partner g and a partner c exist and the five prompts below pass
the token check; stop at 32 facts per relation (--per-relation) or when the candidates run out.
Partners are drawn from ALL candidates of the relation, with one np.random.default_rng(1)
generator used in this order: relations in template order; within a relation, facts in walk
order; for each f first g, then c; the choice is eligible[rng.integers(len(eligible))] with
eligible in stored order. If g has no eligible candidate, c is not drawn. A partner may serve
several facts.

  g is eligible if  g is not f;  n(g_s) = n(f_s);  n(g_o) = n(f_o);
     the two subject strings differ;  neither subject occurs in the other fact's statement;
     no accepted answer of f occurs in statement(g_s, g_o);
     no accepted answer of g occurs in statement(f_s, f_o);
     the first token of " " + g_o is not the first token of " " + a for any accepted answer a
     of f, and the first token of " " + f_o is not that of any accepted answer of g.
  c is eligible if  c is not f and not g;  n(c_s) = n(f_o);
     c's subject differs from f's and from g's;
     neither f's subject nor any accepted answer of f occurs in T(c_s);
     c's subject does not occur in T(f_s).

Five prompts per fact, each = prefix + " " + T(f_s):

  told     statement(f_s, f_o)   a statement about this subject, with its true answer
  wrong    statement(f_s, g_o)   a statement about this subject, with another fact's answer
  other    statement(g_s, g_o)   a statement about another subject (the S5a control)
  answer   statement(g_s, f_o)   the true answer present, attached to another subject
  chain    statement(c_s, f_s)   the subject string seen before, as an object, not as a subject

  e.g. f = (Plaza, Guarenas), g = (Hood County, Granbury), c = (X, ...):
    told    "The capital of Plaza is Guarenas. The capital of Plaza is"
    wrong   "The capital of Plaza is Granbury. The capital of Plaza is"
    other   "The capital of Hood County is Granbury. The capital of Plaza is"
    answer  "The capital of Hood County is Guarenas. The capital of Plaza is"
    chain   "The capital of X is Plaza. The capital of Plaza is"

Token check: the five prompts of a fact must have exactly the same number of tokens, and in each
the subject of the question must map to contiguous tokens that end before the last token. A
candidate that fails is not a fact and the walk continues.

What is recorded
----------------
Read positions: the last token of the prompt ("final", primary) and the last token of the
subject in the question ("subject", secondary). For every condition, position and lens layer:
the measures of s0_measure.read_layer, the leverage as in s5a_measure.py, and four quantities
the third log entry asked for, computed from the same member estimates:
  est_norm = ||mean estimate of h_L||      raw_spread = sqrt(mean over members ||est_k - mean||^2)
  raw_err  = ||mean estimate - h_L||       cos = cosine(mean estimate, h_L)
and per condition and position target_norm = ||h_L||.
Per condition, at the last token: the model's output entropy; log p of the first token of
" " + f_o and of " " + g_o; whether the model's top token is each of those; the top token id;
the prompt's token count; the subject position; the sink flags of both read positions.
Output: results/phaseA/s5b_measures.npz (arrays indexed [condition, position, layer, fact] or
[condition, (position,) fact]) and results/phaseA/s5b_facts.json (facts, partners, prompts).
Options: --limit N (first N facts per relation, smoke test), --pairs-only (build and print the
pairing statistics and three example facts, no model), --threads.

PRE-REGISTERED READING (experiments/s5b_analysis.py applies it)
----------------------------------------------------------------
Unit: one fact. A fact with a sink token at a read position in any condition is dropped for
that position. Statistic: matched-pairs rank-biserial correlation r of (condition A − condition
B), as R1 of S5a: −1 if every fact is lower under A, +1 if every fact is higher. Intervals: 95%
percentile, 2000 resamples of facts inside each relation, ranks held fixed. Nothing is held
fixed in the primary analysis: lens entropy, leverage, KL and state error all respond to the
prompt, so adjusting for them does not isolate anything (review of 2026-11-11).

Endpoints, fixed in advance from S5a:
  E10   last token, layer 10      S5a told − other for D_h: +0.98
  E17   last token, layer 17      S5a: −0.91
  S17   subject token, layer 17   S5a: −0.98
Primary measure: D_h. Secondary, same labels: U_epi and raw_spread.

Check    The prompts do what they are meant to. At the last token the model's top token is the
         first token of the stated object for at least 50% of facts under told (f_o) and under
         wrong (g_o), and is the first token of f_o for at most 20% of facts under other.
Step 1   Replication, told − other. At each endpoint: "replicates" if |r| >= 0.10 with the sign
         S5a had and the interval excluding zero; otherwise "does not replicate".
Step 2   Decomposition, at each endpoint that replicates. For X in (wrong, answer, chain), with
         r_X = r(X − other) and r_T = r(told − other):
           "reproduces"  same sign as r_T, interval excluding zero, |r_X| >= 0.5 |r_T|
           "partly"      same sign, interval excluding zero, 0.10 <= |r_X| < 0.5 |r_T|
           "opposite"    opposite sign, |r_X| >= 0.10, interval excluding zero
           "absent"      otherwise
         Truth, r(told − wrong): "truth matters" if |r| >= 0.10 with the interval excluding
         zero; otherwise "no difference".

What each outcome would mean, written before the run:
  wrong reproduces, truth shows no difference   the effect belongs to a statement having been
                                                given about this subject, whatever it says. The
                                                model copies a supplied association; the correct
                                                fact adds nothing.
  chain reproduces                              having seen the subject string is enough
  answer reproduces                             having seen the answer string is enough
  none reproduces, truth matters                it needs the correct fact
Mixtures are reported as mixtures. These are labels for prompt effects, not proofs of mechanism.

Declared secondary, descriptive, no labels: r of every condition against other at every layer
0-23 for D_h, U_epi and raw_spread, both positions; the same for U_ale, KL, raw_err, est_norm,
target_norm and cos; told − other with a cubic in the within-relation rank of U_ale held fixed
(R2 of S5a) at the three endpoints, to tie back to the S5a verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bayeslens.provenance import pinned_revision, validate_lens_revision

from bayeslens.hooks import ResidualTap
from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.probe import Decoder
from bayeslens.stats import ChunkStore, sink_mask, with_intercept
from s0_measure import LAYER_KEYS, entropy, log, read_layer
from s1_measure import subject_span

CONDS = ("told", "wrong", "other", "answer", "chain")
POSITIONS = ("subject", "final")
EXTRA_KEYS = ("est_norm", "raw_spread", "raw_err", "cos")


def occurs(words, text):
    """``words`` occurs in ``text`` as whole words (not flanked by a \\w character), ignoring case."""
    return re.search(r"(?<!\w)" + re.escape(words) + r"(?!\w)", text, flags=re.IGNORECASE) is not None


class Pairing:
    """Facts and partners, exactly as the docstring specifies."""

    def __init__(self, tok, templates):
        self.tok, self.templates = tok, templates

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def n(self, x):
        return len(self.ids(" " + x))

    def first(self, x):
        return self.ids(" " + x)[0]

    def prepare(self, rows):
        """Per candidate of one relation: s, o, T(s), statement(s, o), n(s), n(o), first tokens."""
        out = []
        for r in rows:
            s, o = r["subj"].strip(), r["obj"].strip().rstrip(".")
            t = self.templates[r["prop"]].format(s=s)
            out.append(dict(row=r, s=s, o=o, T=t, st=t + " " + o + ".", ns=self.n(s), no=self.n(o),
                            first_o=self.first(o), first_ans={self.first(a) for a in r["answers"]}))
        return out

    @staticmethod
    def g_eligible(f, g):
        return (g is not f and g["ns"] == f["ns"] and g["no"] == f["no"] and g["s"] != f["s"]
                and not occurs(f["s"], g["st"]) and not occurs(g["s"], f["st"])
                and not any(occurs(a, g["st"]) for a in f["row"]["answers"])
                and not any(occurs(a, f["st"]) for a in g["row"]["answers"])
                and g["first_o"] not in f["first_ans"] and f["first_o"] not in g["first_ans"])

    @staticmethod
    def c_eligible(f, g, c):
        return (c is not f and c is not g and c["ns"] == f["no"] and c["s"] != f["s"]
                and c["s"] != g["s"]
                and not occurs(f["s"], c["T"])
                and not any(occurs(a, c["T"]) for a in f["row"]["answers"])
                and not occurs(c["s"], f["T"]))

    def prompts(self, f, g, c):
        st = lambda s, o, prop: self.templates[prop].format(s=s) + " " + o + "."
        prop = f["row"]["prop"]
        pre = dict(told=st(f["s"], f["o"], prop), wrong=st(f["s"], g["o"], prop),
                   other=st(g["s"], g["o"], prop), answer=st(g["s"], f["o"], prop),
                   chain=st(c["s"], f["s"], prop))
        return {k: pre[k] + " " + f["T"] for k in CONDS}, pre

    def token_check(self, f, prompts, pre):
        """(True, per-condition token info) or (False, reason)."""
        lead = len(self.templates[f["row"]["prop"]].split("{s}")[0])
        info, lens = {}, set()
        for k in CONDS:
            full = prompts[k]
            a = len(pre[k]) + 1 + lead
            assert full[a: a + len(f["s"])] == f["s"]
            enc = self.tok(full, add_special_tokens=False, return_offsets_mapping=True)
            try:
                span = subject_span(enc["offset_mapping"], a, a + len(f["s"]))
            except AssertionError:
                return False, "subject not contiguous"
            if span[-1] >= len(enc["input_ids"]) - 1:
                return False, "subject reaches the last token"
            lens.add(len(enc["input_ids"]))
            info[k] = dict(n_tok=len(enc["input_ids"]), pos_subject=span[-1], ids=enc["input_ids"])
        if len(lens) != 1:
            return False, "token counts differ"
        return True, info

    def build(self, candidates, per_relation, seed=1):
        rng = np.random.default_rng(seed)
        facts, stats = [], {}
        for prop in self.templates:
            pool = self.prepare(candidates.get(prop, []))
            st = Counter()
            kept = 0
            for f in pool:
                if kept == per_relation:
                    break
                st["walked"] += 1
                el = [g for g in pool if self.g_eligible(f, g)]
                if not el:
                    st["no eligible g"] += 1
                    continue
                g = el[rng.integers(len(el))]
                el = [c for c in pool if self.c_eligible(f, g, c)]
                if not el:
                    st["no eligible c"] += 1
                    continue
                c = el[rng.integers(len(el))]
                prompts, pre = self.prompts(f, g, c)
                ok, info = self.token_check(f, prompts, pre)
                if not ok:
                    st[f"token check: {info}"] += 1
                    continue
                kept += 1
                part = lambda x: dict(id=x["row"]["id"], subj=x["s"], obj=x["o"])
                facts.append(dict(
                    **f["row"], f_s=f["s"], f_o=f["o"], g=part(g), c=part(c), prompts=prompts,
                    n_tok=info["told"]["n_tok"],
                    pos_subject={k: info[k]["pos_subject"] for k in CONDS},
                    _ids={k: info[k]["ids"] for k in CONDS}, first_fo=f["first_o"],
                    first_go=g["first_o"]))
            st["facts"] = kept
            st["candidates"] = len(pool)
            stats[prop] = dict(st)
        return facts, stats


def report_pairing(facts, stats):
    log("pairing, per relation (candidates; walked; facts; rejected and why):")
    for prop, st in stats.items():
        why = {k: v for k, v in st.items() if k not in ("walked", "facts", "candidates")}
        log(f"  {prop:<15} candidates {st['candidates']:>4}; walked {st.get('walked', 0):>4}; "
            f"facts {st['facts']:>3}; rejected {sum(why.values()):>4} {why if why else ''}")
    walked = sum(st.get("walked", 0) for st in stats.values())
    rej = Counter()
    for st in stats.values():
        for k, v in st.items():
            if k not in ("walked", "facts", "candidates"):
                rej[k] += v
    log(f"  total: {len(facts)} facts in {sum(st['facts'] > 0 for st in stats.values())} relations; "
        f"{walked} candidates walked, {sum(rej.values())} rejected {dict(rej)}")
    for role in ("g", "c"):
        use = Counter(f[role]["id"] for f in facts)
        hist = Counter(use.values())
        log(f"  partner {role}: {len(use)} distinct candidates serve {len(facts)} facts; "
            f"times served -> number of partners: {dict(sorted(hist.items()))}; "
            f"max {max(use.values()) if use else 0}")
    both = Counter()
    for f in facts:
        both[f["g"]["id"]] += 1
        both[f["c"]["id"]] += 1
    fact_ids = {f["id"] for f in facts}
    log(f"  partners that are themselves facts: g {sum(f['g']['id'] in fact_ids for f in facts)}, "
        f"c {sum(f['c']['id'] in fact_ids for f in facts)}; a candidate serving as both g and c "
        f"(in any facts): {len({f['g']['id'] for f in facts} & {f['c']['id'] for f in facts})}")
    tok_n = Counter(f["n_tok"] for f in facts)
    log(f"  prompt token counts: min {min(tok_n)}, max {max(tok_n)}")
    for i in (0, len(facts) // 2, len(facts) - 1):
        f = facts[i]
        log(f"  example fact {i}: [{f['prop']}] f = ({f['f_s']}, {f['f_o']}), "
            f"g = ({f['g']['subj']}, {f['g']['obj']}), c = ({f['c']['subj']}, {f['c']['obj']}); "
            f"{f['n_tok']} tokens; answers {f['answers']}")
        for k in CONDS:
            log(f"    {k:<7} {f['prompts'][k]!r}  (subject ends at token {f['pos_subject'][k]})")


@torch.no_grad()
def extras(lens, h_l, h_last, layer):
    """est_norm, raw_spread, raw_err, cos from the members' estimates of h_L.  [B, d] float64."""
    est = lens.predict_members(h_l, layer)                             # [K, B, d]
    mean = est.mean(0)
    return dict(est_norm=mean.norm(dim=-1),
                raw_spread=(est - mean).pow(2).sum(-1).mean(0).sqrt(),
                raw_err=(mean - h_last).norm(dim=-1),
                cos=torch.nn.functional.cosine_similarity(mean, h_last, dim=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default=None, help="Immutable model/tokenizer commit (verified 410M revision by default)")
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--candidates", default="results/phaseA/s5b_candidates.json")
    ap.add_argument("--lens", default="results/phaseA/lens_K16_m32_seed0.pt")
    ap.add_argument("--stats", default="results/phaseA/stats")
    ap.add_argument("--out", default="results/phaseA/s5b_measures.npz")
    ap.add_argument("--facts-out", default="results/phaseA/s5b_facts.json")
    ap.add_argument("--per-relation", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N facts per relation (smoke test)")
    ap.add_argument("--pairs-only", action="store_true",
                    help="build and print the pairing statistics and three example facts, no model")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    log(f"docstring sha256 {hashlib.sha256(__doc__.encode()).hexdigest()[:16]}")

    spec = json.load(open(args.candidates))
    templates = spec["templates"]
    tok = AutoTokenizer.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision))
    facts, stats = Pairing(tok, templates).build(spec["candidates"], args.per_relation, seed=1)
    report_pairing(facts, stats)
    if args.pairs_only:
        return
    if args.limit is not None:
        count = Counter()
        keep = []
        for f in facts:
            if count[f["prop"]] < args.limit:
                count[f["prop"]] += 1
                keep.append(f)
        facts = keep
    n, nc = len(facts), len(CONDS)

    model = AutoModelForCausalLM.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision), dtype=torch.float32).eval()
    dec = Decoder(model)
    lens = LensEnsemble.load(args.lens)
    validate_lens_revision(lens.meta, args.model, pinned_revision(args.model, args.revision))
    n_layers = lens.n_layers

    # ---- 1. one forward pass per prompt; keep the two read positions ------------
    h_all = torch.empty(n_layers + 1, nc, 2, n, model.config.hidden_size)   # [L+1, cond, pos, n, d]
    y = torch.empty(nc, 2, n, dtype=torch.long)
    cols = {k: np.zeros((nc, n)) for k in (
        "model_ent", "logp_fo", "logp_go", "top_is_fo", "top_is_go", "top_id", "n_prompt_tok",
        "pos_subject", "sink_subject", "sink_final")}
    t0 = time.time()
    for i, f in enumerate(facts):
        fo, go = f["first_fo"], f["first_go"]
        for c, cond in enumerate(CONDS):
            ids = torch.tensor(f["_ids"][cond])
            ps, pf = f["pos_subject"][cond], len(ids) - 1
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
            y[c, 0, i], y[c, 1, i] = ids[ps + 1], fo
            top = int(lp.argmax())
            row = dict(model_ent=float(entropy(lp.exp(), lp)), logp_fo=float(lp[fo]),
                       logp_go=float(lp[go]), top_is_fo=float(top == fo), top_is_go=float(top == go),
                       top_id=top, n_prompt_tok=len(ids), pos_subject=ps,
                       sink_subject=float(sink[ps]), sink_final=float(sink[pf]))
            for k, v in row.items():
                cols[k][c, i] = v
        if (i + 1) % 100 == 0:
            log(f"forward: {i + 1}/{n} facts, {time.time() - t0:.0f}s")
    log(f"forward pass done: {nc * n} prompts in {time.time() - t0:.0f}s; sink at subject "
        f"{int(cols['sink_subject'].sum())}, at final {int(cols['sink_final'].sum())}")

    # ---- 2. lens measures, every condition, both positions, every layer --------
    store = ChunkStore(args.stats)
    lam_rel = lens.meta["lam_rel"]
    out = {k: np.zeros((nc, 2, n_layers, n)) for k in LAYER_KEYS + ("leverage",) + EXTRA_KEYS}
    t0 = time.time()
    for layer in range(n_layers):
        xtx = store.layer(layer)[0].sum(0)                               # [d+1, d+1] float64
        d = xtx.shape[0] - 1
        reg = torch.zeros(d + 1, dtype=torch.float64)
        reg[:d] = lam_rel * torch.diagonal(xtx)[:d].mean()               # as in ridge_solve
        g = torch.linalg.inv(xtx + torch.diag(reg))
        for c in range(nc):
            for p in range(2):
                x = with_intercept(h_all[layer, c, p].double())
                out["leverage"][c, p, layer] = torch.einsum("np,pq,nq->n", x, g, x).numpy()
                rows = {k: [] for k in LAYER_KEYS + EXTRA_KEYS}
                for s in range(0, n, args.batch):
                    sl = slice(s, s + args.batch)
                    h_l, h_last = h_all[layer, c, p, sl].double(), h_all[-1, c, p, sl].double()
                    r = read_layer(lens, dec, h_l, h_last, dec.logp(h_last), y[c, p, sl], layer,
                                   check=(s == 0))
                    r.update(extras(lens, h_l, h_last, layer))
                    for k in rows:
                        rows[k].append(r[k].numpy())
                for k in rows:
                    out[k][c, p, layer] = np.concatenate(rows[k])
        rate = (time.time() - t0) / (layer + 1)
        log(f"layer {layer}: {rate:.0f}s/layer, ~{rate * (n_layers - layer - 1) / 60:.0f} min left")
    target_norm = h_all[-1].double().norm(dim=-1).numpy()                # [cond, pos, n]

    np.savez_compressed(
        args.out, conds=np.array(CONDS), positions=np.array(POSITIONS),
        ids=np.array([f["id"] for f in facts]), props=np.array([f["prop"] for f in facts]),
        g_ids=np.array([f["g"]["id"] for f in facts]), c_ids=np.array([f["c"]["id"] for f in facts]),
        first_fo=np.array([f["first_fo"] for f in facts]),
        first_go=np.array([f["first_go"] for f in facts]),
        target_norm=target_norm, **cols, **out,
        config=json.dumps(dict(model=args.model, candidates=args.candidates, lens=args.lens, n=n,
                               per_relation=args.per_relation, limit=args.limit, partner_seed=1,
                               lens_meta=lens.meta)))
    with open(args.facts_out, "w") as fh:
        json.dump(dict(source=args.candidates, templates=templates, conds=CONDS,
                       per_relation=args.per_relation, limit=args.limit, pairing=stats,
                       facts=[{k: v for k, v in f.items() if not k.startswith("_")} for f in facts]),
                  fh, indent=1)
    log(f"written {args.out} and {args.facts_out}")


if __name__ == "__main__":
    main()
