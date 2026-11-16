"""A4f, secondaries S8 and S9 — sensitivity of the A4 verdict to the demonstrations and to single
relations; and a narrowing of S7's reading.

SPEC AND RULE — fixed 2026-11-15 after Codex's review of the few-shot gate (message 12,
results/phaseA/review_codex_2026-11-15.txt) and before any lens reading of pythia-1.4b existed
(the lens fit was running; no measure had been computed). The implementer must not edit this
docstring. The script prints, as its first line, hashlib.sha256(__doc__.encode("utf-8"))
.hexdigest()[:16].

S8 (output-independent overlap screen). Drop every fact for which any accepted answer of length > 1
and any example object of its relation (results/phaseA/a4f_gate.json) match, case-insensitive,
in either direction as whole words (a4_gate.whole_words(answer, object) or
whole_words(object, answer)). The screen uses the fact's answers and the examples only, never the
model's continuation. Then run the PRIMARY analysis of experiments/a4_analysis.py unchanged, with
informative relations recomputed on the remaining facts (>= 10 correct and >= 10 incorrect).
Report the number of facts dropped per relation, the verdict and every measure's label beside the
primary's.

S9 (leave one relation out). For each informative relation of the primary analysis, run the
PRIMARY analysis without that relation's facts. Report the verdict of each run.

Reading (registered).
  - The primary verdict is called "robust" only if S7, S8 and every S9 run give the same verdict.
  - If S8 differs from the primary: "depends on facts whose answer is among the demonstrations".
  - If any S9 run differs: "depends on relation <name>", naming each.
  - S7's own reading ("if S7's verdict equals the primary's, the primary stands") is narrowed here:
    an equal S7 verdict shows only that the verdict does not rest on the flagged successes; it does
    not show independence from copying.
  - Whatever the verdict, A4 speaks for this model, this fact set and this one fixed set of
    demonstrations. A NOTHING verdict does not close the epistemic reading in general; an
    EPISTEMIC verdict does not establish it in general.

Implement by calling a4_analysis.py's functions with the facts filtered, as a4f_s7_copy.py does.
Outputs: results/phaseA/a4f_s8_robust.log, results/phaseA/a4f_s8_robust.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

import a4_analysis
from a4_analysis import CHECK, EPI4, Tee, doc_hash
from a4_gate import SETS, whole_words
from a4f_s7_copy import informative_relations, primary_on

HERE = os.path.dirname(os.path.abspath(__file__))


def fact_answers(fm):
    """Accepted answers of each fact, from the fact files of a4_gate.py, in the npz's order."""
    by_key = {}
    for name, path in SETS:
        for f in json.load(open(path))["facts"]:
            by_key[(name, int(f["id"]))] = f
    out = []
    for s, i, pr in zip(fm["source"], fm["ids"], fm["prop"]):
        f = by_key[(str(s), int(i))]
        assert f["prop"] == str(pr)
        out.append(list(f["answers"]))
    return out


def overlap(answers, objects):
    """S8 screen: an answer of length > 1 and an example object match as whole words, either way."""
    return any(whole_words(a, o) or whole_words(o, a) for a in answers if len(a) > 1 for o in objects)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", default="results/phaseA/a4f_measures.npz")
    ap.add_argument("--facts-model", default="results/phaseA/a4f_facts_model.npz")
    ap.add_argument("--gate", default="results/phaseA/a4f_gate.json")
    ap.add_argument("--primary", default="results/phaseA/a4f.json", help="a4_analysis output, all facts")
    ap.add_argument("--s7", default="results/phaseA/a4f_s7_copy.json")
    ap.add_argument("--log", default="results/phaseA/a4f_s8_robust.log")
    ap.add_argument("--json", default="results/phaseA/a4f_s8_robust.json")
    ap.add_argument("--no-drop", action="store_true", help="sanity check: S8 keeps every fact")
    args = ap.parse_args()
    sys.stdout = Tee(args.log)
    sha = hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16]
    print(sha, flush=True)
    hashes = {"a4f_s8_robust": sha, "a4_analysis": doc_hash(os.path.join(HERE, "a4_analysis.py")),
              "a4f_gate": doc_hash(os.path.join(HERE, "a4f_gate.py")),
              "a4f_s7_copy": doc_hash(os.path.join(HERE, "a4f_s7_copy.py"))}
    print("docstring sha256[:16]: " + "  ".join(f"{k} {v}" for k, v in hashes.items() if k != "a4f_s8_robust"))
    print(f"inputs: {args.measures}, {args.facts_model}, {args.gate}, primary {args.primary}, S7 {args.s7}"
          + ("   [--no-drop: sanity check, S8 drops nothing]" if args.no_drop else ""))

    fm = np.load(args.facts_model)
    n = len(fm["ids"])
    gate = json.load(open(args.gate))
    primary = json.load(open(args.primary))
    assert primary["informative_relations"] == gate["informative_relations"]
    p = primary["results"]["primary"]
    s7 = json.load(open(args.s7))
    assert not s7["no_drop"], "S7 file is a --no-drop sanity run"
    relations = [str(r) for r in fm["relations"]]
    rel = fm["rel"].astype(int)
    correct = fm["correct"].astype(np.float64)
    ms = list(EPI4) + [CHECK]

    # ---- S8: overlap screen on answers and example objects only ----------------------
    answers = fact_answers(fm)
    ex_obj = {r: [e["obj"] for e in ex] for r, ex in gate["examples"].items()}
    flag = np.array([overlap(a, ex_obj[str(pr)]) for a, pr in zip(answers, fm["prop"])])
    keep = np.ones(n, bool) if args.no_drop else ~flag
    inf8 = informative_relations(fm, keep)
    print(f"\nS8 — facts whose accepted answers overlap an example object of their relation "
          f"(whole words, either direction): {int(flag.sum())} of {n}; dropped {int((~keep).sum())}")
    print(f"{'relation':<16} {'n':>5} {'flagged':>8} {'of correct':>11} {'n kept':>7} {'corr kept':>10}")
    for r, name in enumerate(relations):
        m = rel == r
        print(f"{name:<16} {int(m.sum()):>5} {int(flag[m].sum()):>8} {int((flag & (correct == 1))[m].sum()):>11} "
              f"{int((m & keep).sum()):>7} {int(correct[m & keep].sum()):>10}  {'informative' if name in inf8 else ''}")
    print(f"informative relations, recomputed on the kept facts: {len(inf8)}: {', '.join(inf8)}")
    with tempfile.TemporaryDirectory(prefix="a4f_s8_") as work:
        s8, _ = primary_on(args.measures, args.facts_model, keep, inf8, work)
    print(f"\n{'measure':<14} {'primary label':<26} {'S8 label':<26}")
    for m in ms:
        print(f"{m:<14} {p['labels'][m]:<26} {s8['labels'][m]:<26}")
    print(f"primary VERDICT: {p['verdict']};  S8 VERDICT: {s8['verdict']}")

    # ---- S9: leave one informative relation out ---------------------------------------
    print(f"\nS9 — leave one relation out (informative relations of the primary)")
    s9 = {}
    for name in primary["informative_relations"]:
        keep9 = rel != relations.index(name)
        inf9 = [r for r in primary["informative_relations"] if r != name]
        with tempfile.TemporaryDirectory(prefix="a4f_s9_") as work:
            r9, _ = primary_on(args.measures, args.facts_model, keep9, inf9, work)
        s9[name] = r9
        print(f"  without {name:<16} ({int((~keep9).sum()):>4} facts dropped): VERDICT {r9['verdict']:<24} "
              + "; ".join(f"{m}: {r9['labels'][m]}" for m in ms))

    # ---- reading ----------------------------------------------------------------------
    pv = p["verdict"]
    differ9 = [k for k, v in s9.items() if v["verdict"] != pv]
    robust = s7["s7"]["verdict"] == pv and s8["verdict"] == pv and not differ9
    print(f"\nverdicts: primary {pv}; S7 {s7['s7']['verdict']}; S8 {s8['verdict']}; S9 "
          + ", ".join(f"{k}: {v['verdict']}" for k, v in s9.items()))
    readings = []
    if robust:
        readings.append("robust")
    if s8["verdict"] != pv:
        readings.append("depends on facts whose answer is among the demonstrations")
    for k in differ9:
        readings.append(f"depends on relation {k}")
    if s7["s7"]["verdict"] != pv:
        readings.append("depends on copied answers (S7)")
    print("READING (registered): primary verdict " + ("is robust" if robust else "is not robust: "
          + "; ".join(readings)))
    if s7["s7"]["verdict"] == pv:
        print("  (S7 equal: shows only that the verdict does not rest on the flagged successes, "
              "not independence from copying)")
    print("  A4 speaks for this model, this fact set and this one fixed set of demonstrations.")

    with open(args.json, "w") as fh:
        json.dump(a4_analysis.no_nan(dict(
            docstring_sha256=hashes, no_drop=args.no_drop, n_facts=n,
            s8=dict(n_flagged=int(flag.sum()), n_dropped=int((~keep).sum()),
                    flagged_ids=[int(i) for i in fm["ids"][flag]],
                    dropped_per_relation={r: int(flag[rel == k].sum()) for k, r in enumerate(relations)},
                    informative_relations=inf8, result=s8),
            s9=s9, primary=dict(labels=p["labels"], verdict=pv), s7_verdict=s7["s7"]["verdict"],
            robust=robust, readings=readings)), fh, indent=1)
    print(f"\nwritten {args.json}, {args.log}")


if __name__ == "__main__":
    main()
