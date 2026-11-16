"""A4, step 1b — lens readings of pythia-1.4b on the 1,979 bare fact prompts.

SPEC — fixed 2026-11-15 before pythia-1.4b was downloaded or run. The implementer must not
edit this docstring and must run the real measurement once, only after a4_gate.py said PASS
and a4_fit.py's check said PASS. The script prints, as its first line,
hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16].

Inputs: results/phaseA/a4_facts_model.npz (facts in the same order), the lens and leverage
files of a4_fit.py, the model at the recorded commit. CPU only, float32 forward, float64 lens
reads, threads <= 16, `nice -n 10`.

Positions: the last token of the bare prompt ("final", primary) and the last token of the
subject in the prompt ("subject", secondary; subject_span of s1_measure.py). Facts whose read
position is a sink are kept and flagged.

Per fact, position and layer l in {8, 12, 16, 20}, with the definitions of
experiments/s0_measure.py (read_layer) and a1_fresh_measure.py, over the full vocabulary:
  U_tot, U_ale, U_epi, U_epi/U_tot, D_h, D_z;
  raw_spread (the numerator of D_h) and est_norm (its denominator, the norm of the members'
  mean estimate);
  for the all-data translator: s_est_norm (norm of its estimate of h_24), s_ent, s_pmax,
  s_margin, s_kl = KL(model ‖ its reading), s_ce = cross-entropy of its reading against the
  model's full output distribution;
  ens_kl and ens_ce, the same for the ensemble mean reading;
  leverage x̃ᵀG_l x̃.
Per fact and position: the number of subject tokens, and the mean and minimum of
log1p(count) of the subject tokens in results/phaseA/token_counts_fit_docs.npy (the K1
covariates of s1_measure.py). Per fact: the model quantities of a4_facts_model.npz, checked
against a recomputation (model output entropy within 1e-3 nats).

Checks: decompose() agrees with the fast path to 1e-10 on the first batch; D_h equals
raw_spread / est_norm to 1e-9.

Outputs: results/phaseA/a4_measures.npz, results/phaseA/a4_measure.log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from a1_fresh_measure import read_single
from bayeslens.hooks import ResidualTap
from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.probe import Decoder
from bayeslens.stats import sink_mask, with_intercept
from s0_measure import LAYER_KEYS, entropy, read_layer
from s1_measure import subject_span
from s5b_measure import EXTRA_KEYS, extras

MODEL = "EleutherAI/pythia-1.4b"
GATE = "results/phaseA/a4_gate.json"
FIT = "results/phaseA/a4_fit.json"
FACTS = "results/phaseA/a4_facts_model.npz"
TEMPLATES = "results/phaseA/s1_facts.json"
LENS = "results/phaseA/lens14b_K16_seed0.pt"
LEV = "results/phaseA/lens14b_lev.pt"
COUNTS = "results/phaseA/token_counts_fit_docs.npy"
POSITIONS = ("final", "subject")
BATCH = 64
SINGLE_KEYS = ("s_ent", "s_pmax", "s_margin", "s_kl", "s_nll", "s_top1_match", "s_e_h", "s_est_norm")
KEYS = LAYER_KEYS + EXTRA_KEYS + SINGLE_KEYS + ("s_ce", "ens_kl", "ens_ce", "leverage")


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--log", default="results/phaseA/a4_measure.log")
    ap.add_argument("--out", default="results/phaseA/a4_measures.npz")
    ap.add_argument("--facts", default=FACTS, help="facts file (A4f: a4f_facts_model.npz, few-shot prompts)")
    ap.add_argument("--gate", default=GATE, help="gate JSON that must say PASS (A4f: a4f_gate.json)")
    args = ap.parse_args()
    sys.stdout = Tee(args.log)
    print(hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16], flush=True)
    torch.set_num_threads(min(args.threads, 16))

    gate, fit = json.load(open(args.gate)), json.load(open(FIT))
    assert gate["gate"] == "PASS", f"{args.gate} did not pass"
    assert fit["check"]["passed"], "a4_fit.py's check did not pass"
    commit = gate["commit"]
    fm = np.load(args.facts)
    few_shot = "bare_prompt" in fm.files              # a4f_facts_model.npz: prompt = examples + bare prompt
    log(f"facts {args.facts} (few-shot prompts: {few_shot}), gate {args.gate}")
    templates = json.load(open(TEMPLATES))["templates"]
    n = len(fm["ids"])

    tok = AutoTokenizer.from_pretrained(MODEL, revision=commit)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=commit, dtype=torch.float32).eval()
    dec = Decoder(model)
    lens = LensEnsemble.load(LENS)                                     # float64
    layers = list(lens.meta["layers"])
    assert lens.meta["revision"] == commit
    lev = torch.load(LEV, map_location="cpu", weights_only=False)
    assert list(lev["layers"]) == layers
    g = lev["G"].double()
    rows = layers + [model.config.num_hidden_layers]
    tok_logfreq = np.log1p(np.load(COUNTS).astype(np.float64))
    log(f"{n} facts; {MODEL} at {commit}; lens layers {layers}, K={lens.k}")

    # ---- 1. forward pass, two read positions ----------------------------------------
    h_all = torch.empty(len(rows), 2, n, model.config.hidden_size)
    y = torch.empty(2, n, dtype=torch.long)
    per_pos = {k: np.zeros((2, n)) for k in ("n_subj_tok", "subj_logfreq_mean", "subj_logfreq_min",
                                             "subj_logfreq_last", "sink", "pos_index")}
    ent_re = np.zeros(n)
    t0 = time.time()
    for i in range(n):
        prompt, subj = str(fm["prompt"][i]), str(fm["subj"][i]).strip()
        a = len(templates[str(fm["prop"][i])].split("{s}")[0])
        if few_shot:                                  # the subject inside the query line (the last line)
            bare = str(fm["bare_prompt"][i])
            assert prompt.endswith(bare) and prompt[: len(prompt) - len(bare)].endswith("\n")
            a += len(prompt) - len(bare)
        assert prompt[a : a + len(subj)] == subj
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor(enc["input_ids"])
        span = subject_span(enc["offset_mapping"], a, a + len(subj))
        ps, pf = span[-1], len(ids) - 1
        assert 0 < span[0] and ps < pf, f"subject at the edge of the prompt: {prompt!r}"
        with torch.no_grad(), ResidualTap(model) as tap:
            logits = model(input_ids=ids[None]).logits[0]
            h = tap.stacked()                                          # [25, 1, T, d]
        sink = sink_mask(h, lens.medians.float())[0]
        for p, t in ((0, pf), (1, ps)):
            h_all[:, p, i] = h[rows, 0, t]
            per_pos["sink"][p, i] = float(sink[t])
            per_pos["pos_index"][p, i] = t
        lp = logits[pf].double().log_softmax(-1)
        if i == 0:
            err = float((dec.logp(h[-1, 0, pf].double()) - lp).abs().max())
            assert err < 1e-3, f"float64 decoder disagrees with the model head: {err:.2e}"
            log(f"float64 decoder vs model head: max |Δ log p| = {err:.1e}")
        ent_re[i] = float(entropy(lp.exp(), lp))
        y[0, i] = tok(" " + str(fm["obj"][i]).strip(), add_special_tokens=False)["input_ids"][0]
        y[1, i] = ids[ps + 1]
        sf = tok_logfreq[ids[span].numpy()]
        for p in range(2):
            per_pos["n_subj_tok"][p, i] = len(span)
            per_pos["subj_logfreq_mean"][p, i] = sf.mean()
            per_pos["subj_logfreq_min"][p, i] = sf.min()
            per_pos["subj_logfreq_last"][p, i] = sf[-1]
        if (i + 1) % 500 == 0:
            log(f"forward: {i + 1}/{n}, {time.time() - t0:.0f}s")
    ent_err = float(np.abs(ent_re - fm["model_ent"]).max())
    assert ent_err < 1e-3, f"model output entropy differs from {args.facts} by {ent_err:.2e}"
    log(f"forward pass done in {time.time() - t0:.0f}s; model output entropy vs {args.facts}: "
        f"max |Δ| = {ent_err:.2e} nats; sink at final {int(per_pos['sink'][0].sum())}, at subject "
        f"{int(per_pos['sink'][1].sum())}")

    # ---- 2. lens readings ------------------------------------------------------------
    out = {k: np.full((2, len(layers), n), np.nan) for k in KEYS}
    t0, dh_err = time.time(), 0.0
    for li, layer in enumerate(layers):
        for p in range(2):
            acc = {k: [] for k in KEYS}
            for s in range(0, n, BATCH):
                sl = slice(s, s + BATCH)
                h_l, h_last = h_all[li, p, sl].double(), h_all[-1, p, sl].double()
                lpm = dec.logp(h_last)
                h_model = entropy(lpm.exp(), lpm)
                r = read_layer(lens, dec, h_l, h_last, lpm, y[p, sl], li, check=(s == 0))
                r.update(extras(lens, h_l, h_last, li))
                r.update(read_single(lens, dec, h_l, h_last, lpm, y[p, sl], li))
                r["s_ce"] = h_model + r["s_kl"]
                r["ens_kl"] = r["lens_kl"]
                r["ens_ce"] = h_model + r["lens_kl"]
                x = with_intercept(h_l)
                r["leverage"] = torch.einsum("np,pq,nq->n", x, g[li], x)
                dh_err = max(dh_err, float((r["d_h"] - r["raw_spread"] / r["est_norm"]).abs().max()))
                for k in KEYS:
                    acc[k].append(r[k].numpy())
            for k in KEYS:
                out[k][p, li] = np.concatenate(acc[k])
        log(f"layer {layer}: done, {time.time() - t0:.0f}s")
    assert dh_err < 1e-9, f"D_h != raw_spread / est_norm: {dh_err:.2e}"
    assert all(np.isfinite(v).all() for v in out.values())
    log("checks: decompose() agrees with the fast path to 1e-10 on the first batch of every layer "
        f"and position; D_h = raw_spread / est_norm to {dh_err:.1e}")

    copy = {k: fm[k] for k in ("model_ent", "model_pmax", "logp_obj", "obj_top1", "correct",
                               "correct_sub", "rel", "relations", "source", "prop")}
    np.savez_compressed(
        args.out, ids=fm["ids"], layers=np.array(layers), positions=np.array(POSITIONS),
        **out, **per_pos, model_ent_recomputed=ent_re, **{f"fm_{k}": v for k, v in copy.items()},
        config=json.dumps(dict(model=MODEL, commit=commit, facts=args.facts, gate=args.gate, lens=LENS, lev=LEV, counts=COUNTS,
                               n=n, layers=layers, positions=POSITIONS, model_ent_max_diff=ent_err,
                               d_h_max_diff=dh_err, lens_meta={k: v for k, v in lens.meta.items()
                                                               if k not in ("counts", "chunk_tokens")},
                               s_ce_ens_ce="cross-entropy = H(model) + KL, float64",
                               docstring_sha256=hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16])))
    log(f"written {args.out}")


if __name__ == "__main__":
    main()
