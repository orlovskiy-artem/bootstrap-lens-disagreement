"""A4f, secondary S7 — the primary A4 analysis without answers copied from the examples.

SPEC AND RULE — fixed 2026-11-15 at 18:38, after the few-shot gate (a4f_gate.py) PASSED and before
the lens was fitted or any lens reading was taken. Its only input from the gate is the copy flag;
nothing about lens measures was known. The implementer must not edit this docstring. The script
prints, as its first line, hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16].

Why. In the gate, 78 of the 321 correct facts have as their matched answer the object of one of
the relation's examples (field `copy` of results/phaseA/a4f_facts_model.npz): all 10 in `color`,
35 of 75 in `country`, 9 of 28 in `genre`. Without them the correct share is 0.123. A copied answer
may be knowledge or a guess among the shown options; the primary analysis cannot tell. S7 asks
whether the A4 verdict depends on them.

Rule. Run the PRIMARY analysis of experiments/a4_analysis.py (its docstring, unchanged: same
measures, covariates P, thresholds, the 3-of-4-layer rule and verdict table), on the few-shot
measures, with one change: drop every fact with copy = 1. Informative relations are recomputed
on the remaining facts with a4_analysis's threshold (>= 10 correct and >= 10 incorrect). Report
the verdict and every measure's label beside the primary's.

Reading (registered): if S7's verdict equals the primary's, the primary stands as it is. If it
differs, the primary verdict is reported as "depends on copied answers", with both verdicts, and
no claim rests on the primary alone.

Implement by calling a4_analysis.py's functions with the facts filtered; do not re-implement them.
Outputs: results/phaseA/a4f_s7_copy.log, results/phaseA/a4f_s7_copy.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile

import numpy as np

import a4_analysis
from a4_analysis import CHECK, EPI4, LAYERS, Tee, doc_hash, fmt
from a4_gate import MIN_EACH

HERE = os.path.dirname(os.path.abspath(__file__))


def subset_npz(src, dst, keep, n):
    """Copy an npz, keeping the facts ``keep`` on every array whose last axis is the fact axis."""
    z = np.load(src)
    out = {}
    for k in z.files:
        a = z[k]
        out[k] = a[..., keep] if a.ndim >= 1 and a.shape[-1] == n else a
    np.savez(dst, **out)


def informative_relations(fm, keep):
    """a4_gate's threshold: >= MIN_EACH correct and >= MIN_EACH incorrect, on the kept facts."""
    rel, correct = fm["rel"].astype(int)[keep], fm["correct"].astype(np.float64)[keep]
    out = []
    for r, name in enumerate(str(x) for x in fm["relations"]):
        m = rel == r
        if correct[m].sum() >= MIN_EACH and (1 - correct[m]).sum() >= MIN_EACH:
            out.append(name)
    return out


def primary_on(measures, facts_model, keep, informative, work):
    """Run a4_analysis.main() unchanged on the kept facts; return (results.primary, its log)."""
    n = len(np.load(facts_model)["ids"])
    mz, fz, gz = (os.path.join(work, f) for f in ("measures.npz", "facts_model.npz", "gate.json"))
    subset_npz(measures, mz, keep, n)
    subset_npz(facts_model, fz, keep, n)
    json.dump({"informative_relations": informative}, open(gz, "w"))
    lg, js = os.path.join(work, "a4_analysis.log"), os.path.join(work, "a4.json")
    argv, out = sys.argv, sys.stdout
    try:
        sys.argv = ["a4_analysis.py", "--measures", mz, "--facts-model", fz, "--gate", gz,
                    "--log", lg, "--json", js]
        sys.stdout = io.StringIO()                      # a4_analysis tees into its own log
        a4_analysis.main()
        sys.stdout.f.close()
    finally:
        sys.argv, sys.stdout = argv, out
    return json.load(open(js))["results"]["primary"], open(lg).read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", default="results/phaseA/a4f_measures.npz")
    ap.add_argument("--facts-model", default="results/phaseA/a4f_facts_model.npz")
    ap.add_argument("--gate", default="results/phaseA/a4f_gate.json")
    ap.add_argument("--primary", default="results/phaseA/a4f.json", help="a4_analysis output, all facts")
    ap.add_argument("--log", default="results/phaseA/a4f_s7_copy.log")
    ap.add_argument("--json", default="results/phaseA/a4f_s7_copy.json")
    ap.add_argument("--no-drop", action="store_true", help="sanity check: keep the copied facts")
    args = ap.parse_args()
    sys.stdout = Tee(args.log)
    sha = hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16]
    print(sha, flush=True)
    hashes = {"a4f_s7_copy": sha, "a4_analysis": doc_hash(os.path.join(HERE, "a4_analysis.py")),
              "a4f_gate": doc_hash(os.path.join(HERE, "a4f_gate.py"))}
    print(f"docstring sha256[:16]: a4_analysis {hashes['a4_analysis']}  a4f_gate {hashes['a4f_gate']}")
    print(f"inputs: {args.measures}, {args.facts_model}, {args.gate}, primary {args.primary}"
          + ("   [--no-drop: sanity check, nothing dropped]" if args.no_drop else ""))

    fm = np.load(args.facts_model)
    n = len(fm["ids"])
    copy = fm["copy"].astype(bool)
    assert not (copy & (fm["correct"] == 0)).any(), "a copied fact must be correct"
    keep = np.ones(n, bool) if args.no_drop else ~copy
    primary = json.load(open(args.primary))
    gate = json.load(open(args.gate))
    assert primary["informative_relations"] == gate["informative_relations"]
    p = primary["results"]["primary"]

    inf = informative_relations(fm, keep)
    correct = fm["correct"].astype(np.float64)
    print(f"facts: {n}; copy = 1: {int(copy.sum())} (of {int(correct.sum())} correct); "
          f"dropped: {int((~keep).sum())}; kept {int(keep.sum())}, correct {int(correct[keep].sum())} "
          f"(share {correct[keep].mean():.4f})")
    print(f"informative relations, recomputed on the kept facts (>= {MIN_EACH} correct and >= "
          f"{MIN_EACH} incorrect): {len(inf)}: {', '.join(inf)}")
    print(f"informative relations of the primary: {len(gate['informative_relations'])}: "
          f"{', '.join(gate['informative_relations'])}")
    rel = fm["rel"].astype(int)
    print(f"\n{'relation':<16} {'n all':>6} {'corr all':>9} {'copies':>7} {'n kept':>7} {'corr kept':>10}")
    for r, name in enumerate(str(x) for x in fm["relations"]):
        m = rel == r
        print(f"{name:<16} {int(m.sum()):>6} {int(correct[m].sum()):>9} {int(copy[m].sum()):>7} "
              f"{int((m & keep).sum()):>7} {int(correct[m & keep].sum()):>10}"
              f"  {'informative' if name in inf else ''}")

    with tempfile.TemporaryDirectory(prefix="a4f_s7_") as work:
        s7, inner_log = primary_on(args.measures, args.facts_model, keep, inf, work)

    ms = list(EPI4) + [CHECK]
    print("\nS7 — PRIMARY analysis of a4_analysis.py (covariates P, final position, label `correct`), "
          "facts with copy = 1 dropped\n")
    print(f"{'layer':>5}  " + "  ".join(f"{m:>22}" for m in ms))
    for l in LAYERS:
        print(f"{l:>5}  " + "  ".join(fmt(s7["rho"][m][str(l)]) for m in ms))
    print("\nprimary (all facts), same table:")
    print(f"{'layer':>5}  " + "  ".join(f"{m:>22}" for m in ms))
    for l in LAYERS:
        print(f"{l:>5}  " + "  ".join(fmt(p["rho"][m][str(l)]) for m in ms))
    print(f"\n{'measure':<14} {'primary label':<26} {'S7 label':<26}")
    for m in ms:
        print(f"{m:<14} {p['labels'][m]:<26} {s7['labels'][m]:<26}")
    same = s7["verdict"] == p["verdict"]
    print(f"\nprimary VERDICT: {p['verdict']}")
    print(f"S7 VERDICT:      {s7['verdict']}")
    reading = ("the primary stands as it is" if same else
               "the primary verdict depends on copied answers; no claim rests on the primary alone")
    print(f"S7 READING (registered): verdicts {'equal' if same else 'differ'}: {reading}")

    with open(args.json, "w") as fh:
        json.dump(a4_analysis.no_nan(dict(
            docstring_sha256=hashes, no_drop=args.no_drop, n_facts=n, n_copy=int(copy.sum()),
            n_kept=int(keep.sum()), correct_kept=int(correct[keep].sum()),
            informative_relations_s7=inf, informative_relations_primary=gate["informative_relations"],
            s7=s7, primary=dict(labels=p["labels"], verdict=p["verdict"]),
            verdicts_equal=same, reading=reading, a4_analysis_log_on_kept_facts=inner_log)), fh, indent=1)
    print(f"\nwritten {args.json}, {args.log}")


if __name__ == "__main__":
    main()
