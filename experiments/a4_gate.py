"""A4, step 0 — does pythia-1.4b know enough of the facts for a fair test? Model only, no lens.

SPEC AND RULE — fixed 2026-11-15 before pythia-1.4b was downloaded or run on anything. The
implementer must not edit this docstring, must not change the rule after seeing output, and
must run the real script once. The script prints, as its first line, the sha256 (first 16 hex
digits) of this docstring, computed as hashlib.sha256(__doc__.encode("utf-8")).hexdigest().

Why. On pythia-410m the lens-disagreement tests of the epistemic reading were weak because the
model answered 6.9% of the PopQA facts (docs/12-negative-methods-note.md §3.3). A4 re-tests on
EleutherAI/pythia-1.4b: same tokenizer, same training corpus, 24 layers, width 2048. This step
decides whether that re-test can mean anything. If the gate fails, nothing else of A4 is run.

Model. EleutherAI/pythia-1.4b, main branch; record the resolved commit hash. This is the only
script of A4 allowed to download (HF_HUB_OFFLINE=0 for the download only); prefer safetensors.
CPU only, float32 weights, torch threads <= 16, run under `nice -n 10`. Never touch the GPU or
other processes on this shared machine.

Facts. All 1,525 facts of results/phaseA/s1_facts.json and all 454 of
results/phaseA/s5b_facts.json: 1,979 facts, each with its bare cloze prompt (field `prompt`),
its relation (`prop`) and its accepted answers (`answers`). Record which set each came from.

Per fact, at the last token of the bare prompt:
  - an 8-token greedy continuation, as in experiments/s1_measure.py;
  - correct_sub: an accepted answer of length > 1 occurs in the continuation, case-insensitive,
    as a substring — exactly the rule of s1_measure.py;
  - correct: an accepted answer of length > 1 occurs in the continuation as whole words,
    case-insensitive (regex word boundaries around the escaped answer). PRIMARY label.
  - model output entropy (nats), top probability, log p of the first token of " " + object
    (as in s1_measure.py), and whether that token is the top-1 prediction.

RULE (registered). Use `correct`. A relation is informative if it holds at least 10 correct
and at least 10 incorrect facts (both sets pooled). The gate PASSES only if all three hold:
  (a) the share of correct facts over all 1,979 is at least 0.15;
  (b) at least 5 relations are informative, and together they hold at least 150 correct facts;
  (c) on the 1,525 S1 facts, the Spearman correlation of F2 = log10(1 + count_so) with
      `correct`, ranks taken within relation and pooled as in experiments/s1_analysis.py, is
      positive with its 95% interval above zero (1,000 resamples of facts within relation,
      seed 0).
Otherwise the gate FAILS. Print PASS or FAIL with the value of each condition.

Also report (descriptive, no labels): correct and correct_sub shares overall, per relation and
per source set; the same with pythia-410m's S1 figure beside it (6.9% substring, from
results/phaseA/s1.log); the Spearman of F1 = log10(1 + count_s) with correct; the median
model output entropy for correct and incorrect facts.

Outputs: results/phaseA/a4_gate.log, results/phaseA/a4_gate.json (the gate, its three values,
the model's commit hash), results/phaseA/a4_facts_model.npz (per-fact arrays and the fact ids,
source set and relation). No hidden states are stored.
"""

from __future__ import annotations

# SCORING REVISION: historical docstring above is retained as archival specification.
# New runs use punctuation-safe lexical matching and separate legacy/strict labels.
# Defaults target revision_results/scoring/, leaving phaseA artifacts untouched.
from pathlib import Path
from bayeslens.scoring import (score, matched_answers, lexical_match, legacy_substring, legacy_whole_words)

import argparse
import hashlib
import json
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from s0_measure import entropy
from s1_analysis import FactBootstrap, rank_within

MODEL = "EleutherAI/pythia-1.4b"
SETS = (("s1", "results/phaseA/s1_facts.json"), ("s5b", "results/phaseA/s5b_facts.json"))
NEW_TOKENS = 8
MIN_SHARE, MIN_REL, MIN_REL_CORRECT, MIN_EACH = 0.15, 5, 150, 10
N_BOOT, SEED = 1000, 0


class Tee:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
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


def whole_words(ans, text):
    """``ans`` occurs in ``text`` between regex word boundaries, ignoring case."""
    return lexical_match(ans, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N facts per set (smoke test)")
    ap.add_argument("--log", default="revision_results/scoring/a4_gate.log")
    ap.add_argument("--json", default="revision_results/scoring/a4_gate.json")
    ap.add_argument("--npz", default="revision_results/scoring/a4_facts_model.npz")
    args = ap.parse_args()
    for output in (args.log, args.json, args.npz):
        if Path(output).exists():
            raise SystemExit("Output exists; choose new output paths; archived runs must not be overwritten.")
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(args.log)
    print(hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16], flush=True)
    torch.set_num_threads(min(args.threads, 16))

    # ---- facts ---------------------------------------------------------------------
    facts, templates = [], None
    for name, path in SETS:
        spec = json.load(open(path))
        if templates is None:
            templates = spec["templates"]
        assert spec["templates"] == templates, f"{path}: templates differ from s1_facts.json"
        for f in spec["facts"][: args.limit]:
            facts.append(dict(f, source=name))
    relations = list(templates)
    n = len(facts)
    by_set = {s: sum(f["source"] == s for f in facts) for s, _ in SETS}
    log(f"facts: {n} " + str(by_set))

    # ---- model -----------------------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(MODEL, revision="fedc38a16eea3bd36a96b906d78d11d2ce18ed79")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision="fedc38a16eea3bd36a96b906d78d11d2ce18ed79", dtype=torch.float32).eval()
    commit = getattr(model.config, "_commit_hash", None)
    log(f"model {MODEL} at commit {commit}; {sum(p.numel() for p in model.parameters()) / 1e9:.3f}B "
        f"parameters, {model.config.num_hidden_layers} layers, width {model.config.hidden_size}, "
        f"float32, CPU, {torch.get_num_threads()} threads")

    first = lambda s: tok(" " + s.strip(), add_special_tokens=False)["input_ids"][0]
    cols = {k: np.zeros(n) for k in ("correct", "correct_sub", "correct_legacy", "correct_strict", "correct_strict_article", "model_ent", "model_pmax",
                                     "logp_obj", "obj_top1", "n_prompt_tok")}
    top_tok = np.zeros(n, dtype=np.int64)
    gens, t0 = [], time.time()
    for i, f in enumerate(facts):
        ids = torch.tensor(tok(f["prompt"], add_special_tokens=False)["input_ids"])
        with torch.no_grad():
            out = model.generate(ids[None], max_new_tokens=NEW_TOKENS, do_sample=False,
                                 pad_token_id=tok.eos_token_id, return_dict_in_generate=True,
                                 output_logits=True)
        lp = out.logits[0][0].double().log_softmax(-1)                  # last prompt token
        text = tok.decode(out.sequences[0, len(ids):])
        gens.append(text)
        answers = [a for a in f["answers"] if len(a) > 1]
        gold = first(f["obj"])
        row = dict(
            correct=float(score(answers, text)),
            correct_legacy=float(any(legacy_whole_words(a, text) for a in answers)),
            correct_strict=float(score(answers, text, "strict")),
            correct_strict_article=float(score(answers, text, "strict_article")),
            correct_sub=float(any(a.lower() in text.lower() for a in answers)),
            model_ent=float(entropy(lp.exp(), lp)), model_pmax=float(lp.max().exp()),
            logp_obj=float(lp[gold]), obj_top1=float(int(lp.argmax()) == gold),
            n_prompt_tok=len(ids))
        for k, v in row.items():
            cols[k][i] = v
        top_tok[i] = int(lp.argmax())
        if (i + 1) % 250 == 0:
            log(f"{i + 1}/{n} prompts, {time.time() - t0:.0f}s")
    log(f"done: {n} prompts in {time.time() - t0:.0f}s")

    src = np.array([f["source"] for f in facts])
    prop = np.array([f["prop"] for f in facts])
    rel = np.array([relations.index(p) for p in prop])
    num = lambda k: np.array([np.nan if f.get(k) is None else f[k] for f in facts], dtype=np.float64)
    count_s, count_so = num("count_s"), num("count_so")
    correct, correct_sub = cols["correct"], cols["correct_sub"]

    # ---- rule ------------------------------------------------------------------------
    share = float(correct.mean())
    per_rel = {}
    for r, name in enumerate(relations):
        m = rel == r
        per_rel[name] = dict(n=int(m.sum()), correct=int(correct[m].sum()),
                             incorrect=int((1 - correct[m]).sum()),
                             correct_sub=int(correct_sub[m].sum()))
    informative = [r for r, v in per_rel.items() if v["correct"] >= MIN_EACH and v["incorrect"] >= MIN_EACH]
    inf_correct = sum(per_rel[r]["correct"] for r in informative)
    s1m = src == "s1"
    boot = FactBootstrap(rel, s1m, N_BOOT, SEED)
    rs = lambda x: rank_within(np.asarray(x, dtype=np.float64), rel, s1m)
    f2 = np.log10(1 + np.where(s1m, count_so, 0))
    f1 = np.log10(1 + np.where(s1m, count_s, 0))
    c_f2 = boot.partial(rs(correct), rs(f2))
    c_f1 = boot.partial(rs(correct), rs(f1))
    ok_a = share >= MIN_SHARE
    ok_b = len(informative) >= MIN_REL and inf_correct >= MIN_REL_CORRECT
    ok_c = c_f2[0] > 0 and c_f2[1] > 0
    gate = "PASS" if ok_a and ok_b and ok_c else "FAIL"

    print()
    print(f"(a) share correct over all {n} facts: {share:.4f} (need >= {MIN_SHARE}): "
          f"{'yes' if ok_a else 'no'}")
    print(f"(b) informative relations (>= {MIN_EACH} correct and >= {MIN_EACH} incorrect): "
          f"{len(informative)} (need >= {MIN_REL}), holding {inf_correct} correct (need >= "
          f"{MIN_REL_CORRECT}): {'yes' if ok_b else 'no'}")
    print(f"    {', '.join(informative) if informative else '(none)'}")
    print(f"(c) S1 facts ({int(s1m.sum())}): within-relation Spearman of F2 = log10(1 + count_so) "
          f"with correct: {c_f2[0]:+.4f} [{c_f2[1]:+.4f}, {c_f2[2]:+.4f}] (need > 0 with the "
          f"interval above zero): {'yes' if ok_c else 'no'}")
    print(f"GATE: {gate}")

    # ---- descriptive -----------------------------------------------------------------
    ref = None
    try:
        m = re.search(r"accepted answer for ([0-9.]+)%", open("results/phaseA/s1.log").read())
        ref = float(m.group(1)) / 100 if m else None
    except OSError:
        pass
    print("\nDESCRIPTIVE")
    print(f"overall: correct {share:.4f}, correct_sub {correct_sub.mean():.4f}")
    for s, _ in SETS:
        m = src == s
        extra = (f"   (pythia-410m S1, substring: {ref:.3f} from results/phaseA/s1.log)"
                 if s == "s1" and ref is not None else "")
        print(f"set {s:<4} n {int(m.sum()):>5}: correct {correct[m].mean():.4f}, correct_sub "
              f"{correct_sub[m].mean():.4f}{extra}")
    print(f"\n{'relation':<16} {'n':>5} {'correct':>8} {'share':>7} {'sub':>6} {'share':>7} "
          f"{'s1 share':>9} {'s5b share':>9}  informative")
    for r, name in enumerate(relations):
        v = per_rel[name]
        if v["n"] == 0:
            continue
        m = rel == r
        sh = lambda s: (f"{correct[m & (src == s)].mean():.3f}" if (m & (src == s)).any() else "—")
        print(f"{name:<16} {v['n']:>5} {v['correct']:>8} {v['correct'] / v['n']:>7.3f} "
              f"{v['correct_sub']:>6} {v['correct_sub'] / v['n']:>7.3f} {sh('s1'):>9} {sh('s5b'):>9}"
              f"  {'yes' if name in informative else ''}")
    print(f"\nS1 facts: within-relation Spearman of F1 = log10(1 + count_s) with correct: "
          f"{c_f1[0]:+.4f} [{c_f1[1]:+.4f}, {c_f1[2]:+.4f}]")
    ent = cols["model_ent"]
    med_c = float(np.median(ent[correct == 1])) if (correct == 1).any() else float("nan")
    med_i = float(np.median(ent[correct == 0])) if (correct == 0).any() else float("nan")
    print(f"median model output entropy (nats): correct {med_c:.4f}, incorrect {med_i:.4f}")
    print(f"object's first token is top-1: {cols['obj_top1'].mean():.4f}")

    np.savez_compressed(
        args.npz, ids=np.array([f["id"] for f in facts]), source=src, prop=prop, rel=rel,
        relations=np.array(relations), prompt=np.array([f["prompt"] for f in facts]),
        subj=np.array([f["subj"] for f in facts]), obj=np.array([f["obj"] for f in facts]),
        generations=np.array(gens), top_token=top_tok, count_s=count_s, count_so=count_so,
        **cols)
    with open(args.json, "w") as fh:
        json.dump(dict(gate=gate, scoring_policy="lexical-v1", historical_spec_only=True, model=MODEL, commit=commit,
                       docstring_sha256=hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16],
                       n=n, conditions=dict(
                           a=dict(share_correct=share, passed=bool(ok_a)),
                           b=dict(n_informative=len(informative), correct_in_informative=inf_correct,
                                  passed=bool(ok_b)),
                           c=dict(spearman_f2_correct=c_f2, passed=bool(ok_c))),
                       informative_relations=informative, per_relation=per_rel,
                       descriptive=dict(correct_sub_share=float(correct_sub.mean()),
                                        s1_410m_substring_share=ref, spearman_f1_correct=c_f1,
                                        median_entropy_correct=med_c, median_entropy_incorrect=med_i),
                       limit=args.limit), fh, indent=1)
    log(f"written {args.npz}, {args.json}, {args.log}")


if __name__ == "__main__":
    main()
