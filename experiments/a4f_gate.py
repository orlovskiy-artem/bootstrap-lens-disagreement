"""A4f, step 0 — does pythia-1.4b know enough of the facts when asked with few-shot prompts?

SPEC AND RULE — fixed 2026-11-15, after the bare-prompt gate (experiments/a4_gate.py) FAILED and
before any few-shot prompt was run on any model. This is a new spec, not a retry: the bare-prompt
gate stays failed. The implementer must not edit this docstring, must not change the rule after
seeing output, and must run the real script once (a smoke test on --limit facts is allowed and
must write to the scratchpad, not to results/). The script prints, as its first line,
hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16].

Why. On bare cloze prompts pythia-1.4b answered 10.1% of 1,979 facts (results/phaseA/a4_gate.log).
Codex's review noted that the elicitation, not the model's knowledge, may hold the share down.
Few-shot prompts are the cheapest test of that.

Model. EleutherAI/pythia-1.4b at commit fedc38a16eea3bd36a96b906d78d11d2ce18ed79 (the one of
a4_gate.json), from the local cache: HF_HUB_OFFLINE=1, no download. CPU only, float32, torch
threads <= 16, `nice -n 10`. Never touch the GPU or other processes.

Facts. The same 1,979 facts, in the same order, as a4_gate.py (s1_facts.json then s5b_facts.json),
with the same relations, templates and accepted answers.

Examples (demonstrations). From data/popqa/test.tsv (read with python -I; it is data, never code).
A PopQA row is eligible for relation r if its prop is r, its id is not among the 1,979 facts, and
its subject (stripped, case-insensitive) is not the subject of any of the 1,979 facts. Per
relation, take eligible rows in order of s_pop descending (ties: id ascending) and keep a row
only if its obj and its subj (each stripped, case-insensitive) differ from the objects and the
subjects already kept; stop at 4, or when the eligible rows run out. The same examples serve
every fact of the relation. Assert at least 3 per relation (`color` has only 3 distinct objects
among its eligible rows; every other relation is expected to reach 4). Print each relation's
count.

AMENDMENT of 2026-11-15, before any real run, after a smoke test on 3 capital facts per set (no
other output seen): the first registration (sha256[:16] 850cd18218361a18) asserted 4 examples
per relation, which `color` cannot meet, allowed repeated example subjects, and wrote "D.C..".
Changed: the minimum of 3, distinct subjects, and the full-stop rule below. Nothing else.

Prompt. For a fact of relation r with template T (from s1_facts.json):
    T.format(s=subj_1) + " " + obj_1 + ".\\n" + ... + T.format(s=subj_4) + " " + obj_4 + ".\\n"
    + the fact's bare prompt (field `prompt`, unchanged).
(For 3 examples, the same with 3 lines.) If an example object already ends with ".", no second
full stop is added.
The read position is the last token of the bare prompt, which is the last token of the input.

Per fact: an 8-token greedy continuation, truncated at its first newline (if any) before scoring;
correct (PRIMARY: an accepted answer of length > 1 between regex word boundaries, case-insensitive,
exactly a4_gate.whole_words) and correct_sub (substring rule of s1_measure.py); model output
entropy (nats), top probability, log p of the first token of " " + object and whether it is top-1,
all at the read position; the number of prompt tokens.

RULE (registered, identical to a4_gate.py). Use `correct`. A relation is informative if it holds at
least 10 correct and at least 10 incorrect facts. The gate PASSES only if all three hold:
  (a) the share of correct facts over all 1,979 is at least 0.15;
  (b) at least 5 relations are informative, holding together at least 150 correct facts;
  (c) on the 1,525 S1 facts, the within-relation pooled Spearman of F2 = log10(1 + count_so) with
      `correct` (as a4_gate.py: s1_analysis FactBootstrap, 1,000 resamples within relation,
      seed 0) is positive with its 95% interval above zero.
Otherwise FAIL. Print PASS or FAIL with the value of each condition.

If PASS, A4 steps 1a-1c (a4_fit.py, a4_measure.py, a4_analysis.py) run as registered, with this one
change, fixed here: the read prompts are the few-shot prompts of this script, and the analysis
uses this script's `correct` and informative relations. Positions stay "final" (last token of the
input) and "subject" (last subject token inside the query line). The lens fit does not change.
The change is passed to a4_measure.py and a4_analysis.py as an input file option; their docstrings
and rules are not edited. If FAIL, A4 is closed at pythia-1.4b.

Also report (descriptive, no labels):
  - correct and correct_sub shares overall, per relation and per source set, beside the bare-prompt
    shares of a4_facts_model.npz; a cross-table bare correct x few-shot correct;
  - per relation, the 4 examples, and the copy share: of the correct facts, those whose matched
    accepted answer equals one of the relation's example objects (case-insensitive);
  - per relation, the majority baseline: the largest share of facts sharing one obj;
  - the Spearman of F1 = log10(1 + count_s) with correct; median model output entropy for correct
    and incorrect facts.
The copy share and majority baseline are reported, not ruled on: in closed-class relations (sport,
color, religion, genre, occupation) an example object will often be the right answer.

Outputs: results/phaseA/a4f_gate.log, results/phaseA/a4f_gate.json (gate, three values, commit,
the examples), results/phaseA/a4f_facts_model.npz (per-fact arrays, the full prompts, ids, source
set and relation, in a4_facts_model.npz's order). No hidden states are stored.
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
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from a4_gate import SETS, Tee, log, whole_words
from s0_measure import entropy
from s1_analysis import FactBootstrap, rank_within

MODEL = "EleutherAI/pythia-1.4b"
COMMIT = "fedc38a16eea3bd36a96b906d78d11d2ce18ed79"
POPQA = "data/popqa/test.tsv"
BARE = "results/phaseA/a4_facts_model.npz"
NEW_TOKENS, N_EX, MIN_EX = 8, 4, 3
MIN_SHARE, MIN_REL, MIN_REL_CORRECT, MIN_EACH = 0.15, 5, 150, 10
N_BOOT, SEED = 1000, 0

# PopQA is downloaded data: it is parsed by the csv module in an isolated interpreter (python -I)
# that only prints JSON. Nothing from the file is ever executed.
_READ_TSV = r"""
import csv, json, sys
with open(sys.argv[1], newline="", encoding="utf-8") as fh:
    rows = [dict(id=int(r["id"]), subj=r["subj"], prop=r["prop"], obj=r["obj"], s_pop=int(r["s_pop"]))
            for r in csv.DictReader(fh, delimiter="\t")]
json.dump(rows, sys.stdout)
"""


def read_popqa(path):
    out = subprocess.run([sys.executable, "-I", "-c", _READ_TSV, path], check=True,
                         capture_output=True, text=True)
    return json.loads(out.stdout)


def pick_examples(rows, facts, relations):
    """Per relation: eligible rows by s_pop desc (ties id asc), distinct objects and subjects,
    up to 4 (at least 3)."""
    fact_ids = {int(f["id"]) for f in facts}
    fact_subj = {f["subj"].strip().lower() for f in facts}
    examples = {}
    for r in relations:
        elig = [x for x in rows if x["prop"] == r and x["id"] not in fact_ids
                and x["subj"].strip().lower() not in fact_subj]
        elig.sort(key=lambda x: (-x["s_pop"], x["id"]))
        kept, objs, subjs = [], set(), set()
        for x in elig:
            o, s = x["obj"].strip().lower(), x["subj"].strip().lower()
            if o in objs or s in subjs:
                continue
            kept.append(dict(id=x["id"], subj=x["subj"].strip(), obj=x["obj"].strip(), s_pop=x["s_pop"]))
            objs.add(o)
            subjs.add(s)
            if len(kept) == N_EX:
                break
        assert len(kept) >= MIN_EX, f"relation {r!r}: only {len(kept)} examples ({len(elig)} eligible rows)"
        examples[r] = kept
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N facts per set (smoke test)")
    ap.add_argument("--log", default="revision_results/scoring/a4f_gate.log")
    ap.add_argument("--json", default="revision_results/scoring/a4f_gate.json")
    ap.add_argument("--npz", default="revision_results/scoring/a4f_facts_model.npz")
    args = ap.parse_args()
    for output in (args.log, args.json, args.npz):
        if Path(output).exists():
            raise SystemExit("Output exists; choose new output paths; archived runs must not be overwritten.")
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(args.log)
    doc_sha = hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16]
    print(doc_sha, flush=True)
    torch.set_num_threads(min(args.threads, 16))

    # ---- facts (all 1,979 for the example exclusion; --limit only cuts what is run) ----
    all_facts, templates = [], None
    for name, path in SETS:
        spec = json.load(open(path))
        if templates is None:
            templates = spec["templates"]
        assert spec["templates"] == templates, f"{path}: templates differ from s1_facts.json"
        all_facts += [dict(f, source=name) for f in spec["facts"]]
    assert len(all_facts) == 1979, len(all_facts)
    facts = []
    for name, _ in SETS:
        facts += [f for f in all_facts if f["source"] == name][: args.limit]
    relations = list(templates)
    n = len(facts)
    log(f"facts: {n} " + str({s: sum(f['source'] == s for f in facts) for s, _ in SETS}))

    # ---- bare-prompt labels, same order ----------------------------------------------
    bare = np.load(BARE)
    bare_pos = {(str(s), int(i)): k for k, (s, i) in enumerate(zip(bare["source"], bare["ids"]))}
    assert len(bare_pos) == len(bare["ids"]) == 1979
    bidx = np.array([bare_pos[(f["source"], int(f["id"]))] for f in facts])
    if args.limit is None:
        assert (bidx == np.arange(1979)).all(), "fact order differs from a4_facts_model.npz"
    for i, f in zip(bidx, facts):
        assert bare["prompt"][i] == f["prompt"] and bare["prop"][i] == f["prop"]
    bare_correct, bare_sub = bare["correct"][bidx], bare["correct_sub"][bidx]

    # ---- examples and prompts --------------------------------------------------------
    rows = read_popqa(POPQA)
    log(f"PopQA rows read: {len(rows)}")
    examples = pick_examples(rows, all_facts, relations)
    log("examples per relation: " + ", ".join(f"{r} {len(ex)}" for r, ex in examples.items()))
    line = lambda r, e: (templates[r].format(s=e["subj"]) + " " + e["obj"]
                         + ("" if e["obj"].endswith(".") else ".") + "\n")
    prefix = {r: "".join(line(r, e) for e in ex) for r, ex in examples.items()}
    prompts = [prefix[f["prop"]] + f["prompt"] for f in facts]
    print("example prompt (fact 0):\n" + prompts[0] + "\n" + repr(prompts[0]), flush=True)

    # ---- model -----------------------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(MODEL, revision=COMMIT)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=COMMIT, dtype=torch.float32).eval()
    commit = getattr(model.config, "_commit_hash", None)
    assert commit == COMMIT, f"loaded commit {commit}, expected {COMMIT}"
    log(f"model {MODEL} at commit {commit}; {sum(p.numel() for p in model.parameters()) / 1e9:.3f}B "
        f"parameters, float32, CPU, {torch.get_num_threads()} threads")

    first = lambda s: tok(" " + s.strip(), add_special_tokens=False)["input_ids"][0]
    cols = {k: np.zeros(n) for k in ("correct", "correct_sub", "correct_legacy", "correct_strict", "correct_strict_article", "model_ent", "model_pmax",
                                     "logp_obj", "obj_top1", "n_prompt_tok", "copy")}
    top_tok = np.zeros(n, dtype=np.int64)
    gens_raw, gens, matched, t0 = [], [], [], time.time()
    for i, f in enumerate(facts):
        ids = torch.tensor(tok(prompts[i], add_special_tokens=False)["input_ids"])
        bare_ids = tok(f["prompt"], add_special_tokens=False)["input_ids"]
        assert ids[-len(bare_ids):].tolist() == bare_ids, f"bare prompt tokens not at the end: {f['id']}"
        with torch.no_grad():
            out = model.generate(ids[None], max_new_tokens=NEW_TOKENS, do_sample=False,
                                 pad_token_id=tok.eos_token_id, return_dict_in_generate=True,
                                 output_logits=True)
        lp = out.logits[0][0].double().log_softmax(-1)                  # last input token
        if i == 0:
            with torch.no_grad():
                ref = model(input_ids=ids[None]).logits[0, -1].double().log_softmax(-1)
            err = float((ref - lp).abs().max())
            assert err < 1e-4, f"generate first-step logits differ from a forward pass: {err:.2e}"
            log(f"generate step-1 log-softmax vs plain forward, last input token: max |diff| = {err:.1e}")
        raw = tok.decode(out.sequences[0, len(ids):])
        text = raw.split("\n", 1)[0]
        gens_raw.append(raw)
        gens.append(text)
        answers = [a for a in f["answers"] if len(a) > 1]
        hit = [a for a in answers if whole_words(a, text)]
        ex_objs = {e["obj"].lower() for e in examples[f["prop"]]}
        matched.append(" | ".join(hit))
        gold = first(f["obj"])
        row = dict(
            correct=float(bool(hit)),
            correct_legacy=float(any(legacy_whole_words(a, text) for a in answers)),
            correct_strict=float(score(answers, text, "strict")),
            correct_strict_article=float(score(answers, text, "strict_article")),
            correct_sub=float(any(a.lower() in text.lower() for a in answers)),
            model_ent=float(entropy(lp.exp(), lp)), model_pmax=float(lp.max().exp()),
            logp_obj=float(lp[gold]), obj_top1=float(int(lp.argmax()) == gold),
            n_prompt_tok=len(ids), copy=float(any(a.strip().lower() in ex_objs for a in hit)))
        for k, v in row.items():
            cols[k][i] = v
        top_tok[i] = int(lp.argmax())
        if (i + 1) % 250 == 0:
            log(f"{i + 1}/{n} prompts, {time.time() - t0:.0f}s")
    log(f"done: {n} prompts in {time.time() - t0:.0f}s; prompt tokens median "
        f"{np.median(cols['n_prompt_tok']):.0f}, max {cols['n_prompt_tok'].max():.0f}")

    src = np.array([f["source"] for f in facts])
    prop = np.array([f["prop"] for f in facts])
    rel = np.array([relations.index(p) for p in prop])
    num = lambda k: np.array([np.nan if f.get(k) is None else f[k] for f in facts], dtype=np.float64)
    count_s, count_so = num("count_s"), num("count_so")
    correct, correct_sub = cols["correct"], cols["correct_sub"]

    # ---- rule (identical to a4_gate.py) ----------------------------------------------
    share = float(correct.mean())
    per_rel = {}
    for r, name in enumerate(relations):
        m = rel == r
        objs = Counter(f["obj"].strip().lower() for f, mm in zip(facts, m) if mm)
        per_rel[name] = dict(n=int(m.sum()), correct=int(correct[m].sum()),
                             incorrect=int((1 - correct[m]).sum()),
                             correct_sub=int(correct_sub[m].sum()),
                             bare_correct=int(bare_correct[m].sum()),
                             bare_correct_sub=int(bare_sub[m].sum()),
                             copies=int(cols["copy"][m].sum()),
                             majority_baseline=(max(objs.values()) / m.sum()) if m.any() else None)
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
    print("\nDESCRIPTIVE (few-shot beside bare prompt, a4_facts_model.npz)")
    print(f"overall: correct {share:.4f} (bare {bare_correct.mean():.4f}), correct_sub "
          f"{correct_sub.mean():.4f} (bare {bare_sub.mean():.4f})")
    for s, _ in SETS:
        m = src == s
        print(f"set {s:<4} n {int(m.sum()):>5}: correct {correct[m].mean():.4f} (bare "
              f"{bare_correct[m].mean():.4f}), correct_sub {correct_sub[m].mean():.4f} (bare "
              f"{bare_sub[m].mean():.4f})")
    xt = {(b, c): int(((bare_correct == b) & (correct == c)).sum()) for b in (0, 1) for c in (0, 1)}
    print("\ncross-table (rows bare correct, columns few-shot correct):")
    print(f"{'':>12} {'fs 0':>6} {'fs 1':>6}")
    for b in (0, 1):
        print(f"{'bare ' + str(b):>12} {xt[(b, 0)]:>6} {xt[(b, 1)]:>6}")
    print(f"\n{'relation':<16} {'n':>5} {'corr':>5} {'share':>6} {'bare':>6} {'sub':>6} "
          f"{'bare':>6} {'s1':>6} {'s5b':>6} {'copy':>6} {'major':>6}  informative")
    for r, name in enumerate(relations):
        v = per_rel[name]
        if v["n"] == 0:
            continue
        m = rel == r
        sh = lambda s: (f"{correct[m & (src == s)].mean():.3f}" if (m & (src == s)).any() else "—")
        cp = f"{v['copies'] / v['correct']:.3f}" if v["correct"] else "—"
        print(f"{name:<16} {v['n']:>5} {v['correct']:>5} {v['correct'] / v['n']:>6.3f} "
              f"{v['bare_correct'] / v['n']:>6.3f} {v['correct_sub'] / v['n']:>6.3f} "
              f"{v['bare_correct_sub'] / v['n']:>6.3f} {sh('s1'):>6} {sh('s5b'):>6} {cp:>6} "
              f"{v['majority_baseline']:>6.3f}  {'yes' if name in informative else ''}")
    print("  (share/sub: few-shot correct/correct_sub, each with the bare-prompt share beside it; "
          "s1/s5b: few-shot correct per set;\n   copy: share of correct facts whose matched answer "
          "is an example object; major: largest share of facts sharing one obj)")
    n_copy = int(cols["copy"].sum())
    print(f"copy share overall: {n_copy}/{int(correct.sum())}"
          + (f" = {n_copy / correct.sum():.3f}" if correct.sum() else ""))
    print("\nexamples per relation (subj -> obj, s_pop):")
    for name in relations:
        print(f"  {name:<16} " + "; ".join(f"{e['subj']} -> {e['obj']} ({e['s_pop']})"
                                           for e in examples[name]))
    print(f"\nS1 facts: within-relation Spearman of F1 = log10(1 + count_s) with correct: "
          f"{c_f1[0]:+.4f} [{c_f1[1]:+.4f}, {c_f1[2]:+.4f}]")
    ent = cols["model_ent"]
    med_c = float(np.median(ent[correct == 1])) if (correct == 1).any() else float("nan")
    med_i = float(np.median(ent[correct == 0])) if (correct == 0).any() else float("nan")
    print(f"median model output entropy (nats): correct {med_c:.4f}, incorrect {med_i:.4f}")
    print(f"object's first token is top-1: {cols['obj_top1'].mean():.4f}")

    np.savez_compressed(
        args.npz, ids=np.array([f["id"] for f in facts]), source=src, prop=prop, rel=rel,
        relations=np.array(relations), prompt=np.array(prompts),
        bare_prompt=np.array([f["prompt"] for f in facts]),
        subj=np.array([f["subj"] for f in facts]), obj=np.array([f["obj"] for f in facts]),
        generations=np.array(gens), generations_raw=np.array(gens_raw),
        matched_answers=np.array(matched), top_token=top_tok, count_s=count_s, count_so=count_so,
        bare_correct=bare_correct, bare_correct_sub=bare_sub, **cols)
    with open(args.json, "w") as fh:
        json.dump(dict(gate=gate, scoring_policy="lexical-v1", historical_spec_only=True, model=MODEL, commit=commit, docstring_sha256=doc_sha, n=n,
                       conditions=dict(
                           a=dict(share_correct=share, passed=bool(ok_a)),
                           b=dict(n_informative=len(informative), correct_in_informative=inf_correct,
                                  passed=bool(ok_b)),
                           c=dict(spearman_f2_correct=c_f2, passed=bool(ok_c))),
                       informative_relations=informative, per_relation=per_rel, examples=examples,
                       descriptive=dict(correct_sub_share=float(correct_sub.mean()),
                                        bare_correct_share=float(bare_correct.mean()),
                                        bare_correct_sub_share=float(bare_sub.mean()),
                                        cross_table_bare_x_fewshot={f"{b}{c}": v for (b, c), v in xt.items()},
                                        copy_share=(n_copy / correct.sum()) if correct.sum() else None,
                                        spearman_f1_correct=c_f1,
                                        median_entropy_correct=med_c, median_entropy_incorrect=med_i),
                       limit=args.limit), fh, indent=1, default=float)
    log(f"written {args.npz}, {args.json}, {args.log}")


if __name__ == "__main__":
    main()
