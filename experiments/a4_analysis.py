"""A4, step 1c — analysis. Is lens disagreement lower on facts pythia-1.4b knows, beyond baselines?

SPEC AND RULE — fixed 2026-11-15 before pythia-1.4b was downloaded or run. The implementer
must not edit this docstring; must write this script and test it on synthetic data (cases
below) BEFORE a4_measure.py is run; must record the sha256 of the whole file before the
measurement and not change it afterwards except to fix a crash (and then say what changed).
The script prints, as its first line, hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16],
and the docstring hashes of a4_gate.py, a4_fit.py and a4_measure.py.

Data: results/phaseA/a4_measures.npz and a4_facts_model.npz. Label `correct` (whole-word, the
primary label of a4_gate.py). Facts: those in the informative relations of a4_gate.py only.
Layers L = {8, 12, 16, 20}. Position: final (primary).

Statistic: partial Spearman correlation of a measure with `correct`, ranks taken within
relation and pooled, covariates removed by a cubic polynomial in their within-relation ranks —
the method of experiments/s1_analysis.py (Boot.partial); import it, do not re-implement it.
95% intervals from 1,000 resamples of facts within relation, seed 0.

Covariate set P (primary): the K1 covariates (number of subject tokens, mean and minimum
log1p count of the subject tokens), the model's output entropy, the model's top probability,
U_ale at that layer, leverage at that layer, and s_est_norm at that layer (the norm of the
single translator's estimate; method note 4.2 of docs/12-negative-methods-note.md).

Measures: U_epi, U_epi/U_tot, D_h, D_z. Numerator check: raw_spread.

Label of a measure (registered), over the 4 layers:
  "lower on known"          partial rho <= -0.10 with the interval below zero at >= 3 layers
  "weakly lower on known"   the same at -0.05
  "higher on known"         partial rho >= +0.10 with the interval above zero at >= 3 layers
  "weakly higher on known"  the same at +0.05
  "nothing"                 otherwise
(First that applies, in the order lower, higher, weakly lower, weakly higher.)

VERDICT (registered), first that applies:
  EPISTEMIC               >= 3 of the 4 measures "lower on known", and raw_spread at least
                          "weakly lower on known"
  EPISTEMIC, DENOMINATOR  >= 3 of the 4 "lower on known", raw_spread not
  A2                      >= 3 of the 4 "higher on known", and raw_spread at least "weakly
                          higher on known"
  A2, DENOMINATOR         >= 3 of the 4 "higher on known", raw_spread not
  NOTHING                 no measure is "lower on known" or "higher on known"
  MIXED                   otherwise; print every label
Readings fixed now: EPISTEMIC reopens S1, S2 and the steering proposal; A2 makes "disagreement
is higher where the model knows" a paper lead, to be compared with standard detectors; either
DENOMINATOR verdict means the signal is the norm of the mean estimate and not the spread;
NOTHING closes the epistemic line on the Pythia models tested. Expected before the run:
NOTHING, with A2 the next most likely.

Secondary (same statistic, labels printed, no verdict):
  S1  covariates K1 + U_ale only (the S1-style question, without the model's confidence and
      without the norm);
  S2  P without s_est_norm;
  S3  the subject position, covariates P (with that position's quantities);
  S4  `correct_sub` as the label;
  S5  the target split: partial rho of each measure with s_kl and with s_ce, covariates K1 +
      U_ale (method note 4.4), as descriptive A1 numbers on this model;
  S6  the A3 confound on a second model: on the 1,525 S1 facts (all relations), partial rho of
      U_epi and U_ale with F1 = log10(1 + count_s) under K0 (nothing) and K1, final position,
      labels "tracks" (<= -0.10, interval below zero, >= 3 of 4 layers), "weak" (-0.05),
      "reversed" (mirror), "nothing". Expected: U_epi tracks under K0 and not under K1.
Descriptive: per relation, n and share correct; per layer, mean s_kl and the Spearman of U_epi
with U_ale; the partial rho of the model's output entropy with `correct` given K1.

Synthetic tests before the measurement, each must give the intended verdict: (1) planted lower
on known in all four measures and raw spread -> EPISTEMIC; (2) planted higher -> A2; (3) higher
through est_norm only, raw spread flat -> A2, DENOMINATOR; (4) no signal -> NOTHING.

Outputs: results/phaseA/a4_analysis.log, results/phaseA/a4.json.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys

import numpy as np

from s1_analysis import FactBootstrap, no_nan, rank_within
from s5a_analysis import cubic

HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS = (8, 12, 16, 20)
POSITIONS = ("final", "subject")                 # row order of the [2, 4, N] arrays of a4_measures.npz
EPI4 = ("U_epi", "U_epi/U_tot", "D_h", "D_z")
CHECK = "raw_spread"
STRONG, WEAK = 0.10, 0.05
NEED = 3                                         # layers of 4
N_BOOT, SEED = 1000, 0
KNOWN = ("lower on known", "higher on known", "weakly lower on known", "weakly higher on known",
         "nothing")
SIGNED = ("negative", "positive", "weakly negative", "weakly positive", "nothing")
TRACKS = ("tracks", "reversed", "weak", "weakly reversed", "nothing")


def doc_hash(path):
    """sha256[:16] of a module's docstring, read without importing it (== module.__doc__)."""
    doc = ast.get_docstring(ast.parse(open(path, encoding="utf-8").read()), clean=False)
    return hashlib.sha256(doc.encode("utf-8")).hexdigest()[:16]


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


def label(rows, names=KNOWN):
    """Registered label over the 4 layers: [(rho, lo, hi)] -> name.  First that applies:
    lower (-0.10), higher (+0.10), weakly lower (-0.05), weakly higher (+0.05), nothing."""
    neg = lambda t: sum(r <= -t and hi < 0 for r, lo, hi in rows)
    pos = lambda t: sum(r >= t and lo > 0 for r, lo, hi in rows)
    if neg(STRONG) >= NEED:
        return names[0]
    if pos(STRONG) >= NEED:
        return names[1]
    if neg(WEAK) >= NEED:
        return names[2]
    if pos(WEAK) >= NEED:
        return names[3]
    return names[4]


def verdict(labels):
    """labels: measure -> label, for EPI4 and raw_spread."""
    lower = sum(labels[m] == KNOWN[0] for m in EPI4)
    higher = sum(labels[m] == KNOWN[1] for m in EPI4)
    raw = labels[CHECK]
    if lower >= 3 and raw in (KNOWN[0], KNOWN[2]):
        return "EPISTEMIC"
    if lower >= 3:
        return "EPISTEMIC, DENOMINATOR"
    if higher >= 3 and raw in (KNOWN[1], KNOWN[3]):
        return "A2"
    if higher >= 3:
        return "A2, DENOMINATOR"
    if lower == 0 and higher == 0:
        return "NOTHING"
    return "MIXED"


def fmt(c):
    if np.isnan(c[0]):
        return f"{'—':>22}"
    star = "*" if c[1] > 0 or c[2] < 0 else " "
    return f"{c[0]:+.3f}{star} [{c[1]:+.3f},{c[2]:+.3f}]"


def subject_controls(path, ids):
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as src:
        if not np.array_equal(src["ids"], ids):
            raise ValueError("Subject covariates are not aligned with the response IDs")
        ent, top = src["ent_subject"], src["pmax_subject"]
    if any(v.shape != ids.shape or not np.isfinite(v).all() for v in (ent, top)):
        raise ValueError("Invalid subject covariates")
    return ent, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", default="results/phaseA/a4_measures.npz")
    ap.add_argument("--facts-model", default="results/phaseA/a4_facts_model.npz")
    ap.add_argument("--gate", default="results/phaseA/a4_gate.json")
    ap.add_argument("--log", default="revision_results/scoring/a4_analysis.log")
    ap.add_argument("--json", default="revision_results/scoring/a4.json")
    ap.add_argument("--subject-model", help="Aligned subject-position covariates for S3. Omit to skip S3.")
    args = ap.parse_args()
    for path in (args.json,args.log):
        if os.path.exists(path):
            raise FileExistsError(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)),exist_ok=True)
    sys.stdout = Tee(args.log)

    hashes = {"a4_analysis": hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16]}
    print(hashes["a4_analysis"])
    for name in ("a4_gate", "a4_fit", "a4_measure"):
        hashes[name] = doc_hash(os.path.join(HERE, name + ".py"))
    print(f"docstring sha256[:16]: a4_gate {hashes['a4_gate']}  a4_fit {hashes['a4_fit']}  "
          f"a4_measure {hashes['a4_measure']}")
    print(f"inputs: {args.measures}, {args.facts_model}, {args.gate}")

    z = np.load(args.measures)
    fm = np.load(args.facts_model)
    gate = json.load(open(args.gate))
    ids = fm["ids"]
    subject = subject_controls(args.subject_model, ids)
    assert np.array_equal(z["ids"], ids), "a4_measures.npz and a4_facts_model.npz: facts differ"
    assert tuple(int(l) for l in z["layers"]) == LAYERS, z["layers"]
    assert tuple(str(p) for p in z["positions"]) == POSITIONS, z["positions"]
    n = len(ids)
    rel = fm["rel"].astype(int)
    relations = [str(r) for r in fm["relations"]]
    informative = list(gate["informative_relations"])
    inf_idx = [relations.index(r) for r in informative]
    mask = np.isin(rel, inf_idx)
    correct = fm["correct"].astype(np.float64)
    correct_sub = fm["correct_sub"].astype(np.float64)
    print(f"facts: {n}; informative relations ({len(informative)}): {', '.join(informative)}; "
          f"facts used: {int(mask.sum())}, correct {int(correct[mask].sum())}; "
          f"read position a sink: final {int(z['sink'][0][mask].sum())}, "
          f"subject {int(z['sink'][1][mask].sum())} (kept)")
    print(f"statistic: partial Spearman, within-relation ranks pooled, covariates as a cubic in "
          f"their within-relation ranks; 95% intervals from {N_BOOT} resamples of facts within "
          f"relation, seed {SEED}. * = interval excludes zero\n")

    def measures(pi, li):
        epi, tot = z["epi"][pi, li], z["tot"][pi, li]
        return {"U_epi": epi, "U_epi/U_tot": epi / tot, "D_h": z["d_h"][pi, li],
                "D_z": z["d_z"][pi, li], "raw_spread": z["raw_spread"][pi, li]}

    def cov_sets(rs, pi, li):
        k1 = [rs(z["n_subj_tok"][pi]), rs(z["subj_logfreq_mean"][pi]), rs(z["subj_logfreq_min"][pi])]
        ale, lev = rs(z["ale"][pi, li]), rs(z["leverage"][pi, li])
        if pi == 1:
            if subject is None:
                raise ValueError("S3 requires subject-position covariates")
            ent, pmax = map(rs, subject)
        else:
            ent, pmax = rs(fm["model_ent"]), rs(fm["model_pmax"])
        sen = rs(z["s_est_norm"][pi, li])
        cub = lambda cs: [t for c in cs for t in cubic(c)]
        return {"K0": [], "K1": cub(k1), "K1+U_ale": cub(k1 + [ale]),
                "P": cub(k1 + [ent, pmax, ale, lev, sen]),
                "P-s_est_norm": cub(k1 + [ent, pmax, ale, lev])}

    def run(target, pi, cov, msk, names, ms=EPI4 + (CHECK,), boot=None):
        """{measure: {layer: [rho, lo, hi]}} and labels, for one target vector (raw values)."""
        boot = boot or FactBootstrap(rel, msk, N_BOOT, SEED)
        rs = lambda x: rank_within(np.asarray(x, dtype=np.float64), rel, msk)
        out = {m: {} for m in ms}
        for li, l in enumerate(LAYERS):
            mv, cs = measures(pi, li), cov_sets(rs, pi, li)
            t = rs(target(pi, li) if callable(target) else target)
            for m in ms:
                out[m][str(l)] = boot.partial(rs(mv[m]), t, cs[cov])
        labels = {m: label([tuple(out[m][str(l)]) for l in LAYERS], names) for m in ms}
        return out, labels

    def table(title, out, labels):
        print(title)
        ms = list(out)
        print(f"{'layer':>5}  " + "  ".join(f"{m:>22}" for m in ms))
        for l in LAYERS:
            print(f"{l:>5}  " + "  ".join(fmt(out[m][str(l)]) for m in ms))
        print("  labels: " + "; ".join(f"{m}: {labels[m]}" for m in ms) + "\n")

    boot_main = FactBootstrap(rel, mask, N_BOOT, SEED)
    res = {}

    # ---- primary ---------------------------------------------------------------------
    out, labels = run(correct, 0, "P", mask, KNOWN, boot=boot_main)
    v = verdict(labels)
    res["primary"] = dict(rho=out, labels=labels, verdict=v)
    table("PRIMARY — final position, label `correct`, covariates P "
          "(K1, model entropy, model top probability, U_ale, leverage, s_est_norm)", out, labels)
    print(f"VERDICT: {v}")
    if v == "MIXED":
        print("  every label: " + "; ".join(f"{m}: {labels[m]}" for m in labels))
    print()

    # ---- secondary -------------------------------------------------------------------
    print("SECONDARY (labels printed, no verdict)\n")
    sec = {}
    o, lb = run(correct, 0, "K1+U_ale", mask, KNOWN, boot=boot_main)
    sec["S1"] = dict(rho=o, labels=lb); table("S1 — covariates K1 + U_ale, final position", o, lb)
    o, lb = run(correct, 0, "P-s_est_norm", mask, KNOWN, boot=boot_main)
    sec["S2"] = dict(rho=o, labels=lb); table("S2 — P without s_est_norm, final position", o, lb)
    if subject is not None:
        o, lb = run(correct, 1, "P", mask, KNOWN, boot=boot_main)
        sec["S3"] = dict(rho=o, labels=lb, controls="subject-position model entropy and top probability")
        table("S3 — subject position, covariates P", o, lb)
    else:
        print("S3 skipped. Supply --subject-model for aligned subject-position controls.")
    o, lb = run(correct_sub, 0, "P", mask, KNOWN, boot=boot_main)
    sec["S4"] = dict(rho=o, labels=lb); table("S4 — label `correct_sub`, covariates P, final", o, lb)
    s5 = {}
    for tgt in ("s_kl", "s_ce"):
        o, lb = run(lambda pi, li, k=tgt: z[k][pi, li], 0, "K1+U_ale", mask, SIGNED, boot=boot_main)
        s5[tgt] = dict(rho=o, labels=lb)
        table(f"S5 — partial rho of each measure with {tgt}, covariates K1 + U_ale, final", o, lb)
    sec["S5"] = s5
    s1_mask = fm["source"] == "s1"
    f1 = np.log10(1 + np.where(s1_mask, fm["count_s"], 0).astype(np.float64))
    boot_s6 = FactBootstrap(rel, s1_mask, N_BOOT, SEED)
    s6 = {}
    for cov in ("K0", "K1"):
        o, lb = run(f1, 0, cov, s1_mask, TRACKS, ms=("U_epi",), boot=boot_s6)
        rs6 = lambda x: rank_within(np.asarray(x, dtype=np.float64), rel, s1_mask)
        o["U_ale"] = {}
        for li, l in enumerate(LAYERS):
            cs = cov_sets(rs6, 0, li)[cov]
            o["U_ale"][str(l)] = boot_s6.partial(rs6(z["ale"][0, li]), rs6(f1), cs)
        lb["U_ale"] = label([tuple(o["U_ale"][str(l)]) for l in LAYERS], TRACKS)
        s6[cov] = dict(rho=o, labels=lb)
        table(f"S6 — {int(s1_mask.sum())} S1 facts, all relations, F1 = log10(1 + count_s), "
              f"final position, {cov}", o, lb)
    sec["S6"] = s6
    res["secondary"] = sec

    # ---- descriptive -----------------------------------------------------------------
    print("DESCRIPTIVE")
    desc = {"relations": []}
    print(f"{'relation':<16} {'n':>5} {'correct':>8} {'share':>7}  informative")
    for r, name in enumerate(relations):
        m = rel == r
        if not m.any():
            continue
        row = dict(relation=name, n=int(m.sum()), correct=int(correct[m].sum()),
                   share=float(correct[m].mean()), informative=name in informative)
        desc["relations"].append(row)
        print(f"{name:<16} {row['n']:>5} {row['correct']:>8} {row['share']:>7.3f}  "
              f"{'yes' if row['informative'] else ''}")
    rs = lambda x: rank_within(np.asarray(x, dtype=np.float64), rel, mask)
    desc["layers"] = {}
    print(f"\n{'layer':>5} {'mean s_kl':>10} {'Spearman(U_epi, U_ale) within relation':>40}")
    for li, l in enumerate(LAYERS):
        skl = float(z["s_kl"][0, li][mask].mean())
        sp = boot_main.partial(rs(z["epi"][0, li]), rs(z["ale"][0, li]))
        desc["layers"][str(l)] = dict(mean_s_kl=skl, spearman_epi_ale=sp)
        print(f"{l:>5} {skl:>10.4f} {fmt(sp):>40}")
    k1 = [rs(z["n_subj_tok"][0]), rs(z["subj_logfreq_mean"][0]), rs(z["subj_logfreq_min"][0])]
    ent_c = boot_main.partial(rs(fm["model_ent"]), rs(correct), [t for c in k1 for t in cubic(c)])
    desc["model_entropy_vs_correct_given_K1"] = ent_c
    print(f"\npartial rho of the model's output entropy with `correct`, given K1: {fmt(ent_c)}")
    res["descriptive"] = desc

    with open(args.json, "w") as fh:
        json.dump(no_nan(dict(docstring_sha256=hashes, informative_relations=informative,
                              n_facts=n, n_used=int(mask.sum()), layers=list(LAYERS),
                              boot=N_BOOT, seed=SEED, results=res)), fh, indent=1)
    print(f"\nwritten {args.json}")


if __name__ == "__main__":
    main()
