"""A1, confirmation on fresh text — analysis. Applies a rule fixed before the measurement.

SPEC AND RULE — fixed 2026-11-11 before any fresh text was run through the model. The
implementer must not edit this docstring, must write and test this script on synthetic data
before the measurement is run, and must not change it after seeing real output except to fix a
crash (and then must say what changed). The script prints the sha256 of this docstring and of
the docstrings of a1_fresh_measure.py and a1_utility.py.

Everything not restated here is as in experiments/a1_utility.py, and is IMPORTED from it, not
re-implemented: the feature transform, the design matrix, the least-squares risk model, the
kept sets (N − round(q·N) lowest scores, stable sort), selective risk R(q), the gain
G(q) = 1 − R_FULL(q)/R_BASE(q), and the document bootstrap (multinomial counts over documents,
seed 0, 500 resamples, kept sets held fixed). Layers 8-20. q in {0.10, 0.20, 0.30}.

Data: results/phaseA/a1_fresh_measures.npz (fresh positions, experiments/a1_fresh_measure.py);
results/phaseA/s0_measures.npz, s0_leverage.npz and token_counts_fit_docs.npy (the positions the
frozen flag is fitted on).

PART A — the registered flag, frozen, on fresh text
----------------------------------------------------
Fit on ALL S0 positions, per layer, the risk model of a1_utility.py Part 1 for target
T1 = KL(model ‖ ensemble reading) with the registered feature sets
  BASE   U_ale, p_max, leverage, log1p(count of the current token)
  FULL   BASE + U_epi, U_epi/U_tot, D_h, D_z
  BASE+D_h
using the S0 values for the feature transform. Apply the fitted models unchanged to the fresh
positions. Rejection at fixed coverage on the fresh positions. Report per layer R(q)/R(0) for
BASE, FULL, BASE+D_h and the oracle, and G(q) with its interval, over resampled fresh documents.

RULE A (primary: T1, q = 0.20). A layer passes at level (g, a) if G(0.20) >= g with its interval
above zero AND R_FULL(0.20)/R(0) <= a with its interval below 1.
  "confirmed"          7 or more of the 13 layers pass at (0.05, 0.95)
  "weakly confirmed"   7 or more pass at (0.02, 0.98)
  "not confirmed"      otherwise
Expected before the run: confirmed, with G near the 0.06 to 0.08 found on the S0 positions.

Secondary for Part A, same labels where a gain is defined: q = 0.10 and 0.30; BASE+D_h against
BASE; target T2 = top-1 mismatch (1 − top1_match); target cross-entropy = KL + the model's
output entropy (fitted on S0 with that target). Also a frozen threshold: for each of BASE and
FULL the score value that 20% of the S0 positions exceed (in-sample scores); on the fresh
positions report the share rejected at that threshold and the T1 error left, R(kept)/R(all), and
the gain.

PART B — against a single translator
------------------------------------
The question a user without an ensemble would ask: I have one translator and its reading; does
adding an ensemble's disagreement help me flag where that reading is wrong? Fresh positions
only, five folds by fresh document exactly as a1_utility.py Part 1 builds them.
  Target S1 (primary) = s_kl = KL(model ‖ single-translator reading)
  BASE1      s_ent, s_pmax, s_margin, leverage, log1p(count of the current token)
  FULL1      BASE1 + U_epi, U_epi/U_tot, D_h, D_z
  BASE1+D_h  BASE1 + D_h   (D_h needs K affine maps and no unembedding)
Report per layer R(q)/R(0) for BASE1, FULL1, BASE1+D_h, the single features s_ent, leverage,
U_epi and D_h used raw, a random score (np.random.default_rng(1)) and the oracle; G(q) with its
interval; the gap closed (R_BASE1 − R_FULL1)/(R_BASE1 − R_oracle) at the three q; out-of-fold R².

RULE B (primary: S1, q = 0.20), with "pass" defined as in Rule A for FULL1 against BASE1:
  "useful against a single translator"   7 or more of the 13 layers pass at (0.05, 0.95)
  "weak"                                 7 or more pass at (0.02, 0.98)
  "nothing"                              otherwise
No expectation is stated for Part B.

Secondary for Part B, same labels: BASE1+D_h against BASE1; q = 0.10 and 0.30; target = the
single reading's top-1 mismatch (1 − s_top1_match); target = the single reading's cross-entropy
(s_kl + the model's output entropy); FULL1 with raw_spread in place of D_h; and, for comparison
with the fourth log entry, the registered BASE / FULL / T1 of a1_utility.py cross-fitted on the
fresh positions.
Descriptive, per layer: mean s_kl and mean ensemble KL; Spearman of s_ent with U_ale and of
s_kl with the ensemble KL.

Checks the implementation must assert
-------------------------------------
  1. No fresh document id occurs in s0_measures.npz, and every fresh window index is >= 1152.
  2. Part B: no position is scored by a model whose training folds contain its document.
  3. The oracle's R(q) is <= every other ranker's, for every layer, target and q, in both parts.
  4. Part B: the random ranker's R(q)/R(0) is within 0.05 of 1 for S1.
  5. In-sample R² of the fuller model >= that of its baseline wherever two nested models are fitted.

Output: results/phaseA/a1_fresh_analysis.log (stdout) and results/phaseA/a1_fresh.json (no NaN
values: write null). The log gives the three docstring hashes, the number of fresh positions and
documents, then Part A (one row per layer, then the labels), then Part B (one row per layer, then
the labels), then the secondary tables.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os

import numpy as np
from scipy.stats import spearmanr

from pathlib import Path
from purged_window_folds import analysis_splits, fold_diagnostics, write_diagnostics

import a1_utility as U
from a1_utility import (BASE, FULL, N_FOLDS, QS, R2_TOL, SETS, doc_weights, fit, fmt_g, gain,
                        kept_mask, layer_features, load_natural, make_folds, part1_layer, predict,
                        ratio, val)

LAYERS = list(range(8, 21))
FIRST_FRESH = 1152
Q0 = 0.20
LEVELS = ((0.05, 0.95), (0.02, 0.98))
LABELS_A = ("confirmed", "weakly confirmed", "not confirmed")
LABELS_B = ("useful against a single translator", "weak", "nothing")

# Part A: the registered sets of a1_utility.py (BASE, FULL, BASE+D_h), fitted on S0
TARGETS_A = ("T1", "T2", "CE")
RANKERS_A = tuple(SETS) + ("oracle",)
NESTED_A = (("BASE", "FULL"), ("BASE", "BASE+D_h"), ("BASE+D_h", "FULL"))

# Part B: against a single translator, cross-fitted on the fresh positions
BASE1 = ("s_ent", "s_pmax", "s_margin", "leverage", "log_count")
FULL1 = BASE1 + ("U_epi", "U_epi/U_tot", "D_h", "D_z")
BASE1_DH = BASE1 + ("D_h",)
FULL1_RAW = BASE1 + ("U_epi", "U_epi/U_tot", "raw_spread", "D_z")
SETS_B = {"BASE1": BASE1, "FULL1": FULL1, "BASE1+D_h": BASE1_DH, "FULL1(raw_spread)": FULL1_RAW}
SINGLES_B = ("s_ent", "leverage", "U_epi", "D_h")
RANKERS_B = tuple(SETS_B) + SINGLES_B + ("random", "oracle")
TARGETS_B = ("S1", "S2", "SCE")
NESTED_B = (("BASE1", "FULL1"), ("BASE1", "BASE1+D_h"), ("BASE1+D_h", "FULL1"),
            ("BASE1", "FULL1(raw_spread)"))
NESTED_REG = (("BASE", "FULL"), ("BASE", "BASE+D_h"), ("BASE+D_h", "FULL"))

# per-layer arrays of a1_fresh_measures.npz used here
FRESH_LAYER_KEYS = ("tot", "ale", "epi", "pmax", "d_h", "d_z", "lens_kl", "top1_match", "e_h",
                    "leverage", "raw_spread", "s_ent", "s_pmax", "s_margin", "s_kl", "s_top1_match")


def sha(doc):
    return hashlib.sha256(doc.encode()).hexdigest()[:16]


def docstring_of(path):
    return ast.get_docstring(ast.parse(open(path).read()), clean=False)


# ---------------------------------------------------------------- data

def load_fresh(path, counts):
    """Fresh arrays, padded to [max layer + 1, N] so that row l is layer l (rows < 8 are NaN)."""
    z = np.load(path)
    assert [int(l) for l in z["layers"]] == LAYERS
    n = len(z["doc"])
    a = {}
    for k in FRESH_LAYER_KEYS:
        arr = np.full((LAYERS[-1] + 1, n), np.nan)
        arr[LAYERS] = z[k]
        a[k] = arr
    a["log_count"] = np.log1p(counts[z["token"]].astype(np.float64))
    a["model_ent"] = z["model_ent"].astype(np.float64)
    a["_window"] = z["window"].copy()
    return a, z["doc"], z["window"]


def features_b(a, l):
    f = layer_features(a, l)
    f.update(s_ent=a["s_ent"][l], s_pmax=a["s_pmax"][l], s_margin=a["s_margin"][l],
             raw_spread=a["raw_spread"][l])
    return f


def targets_a(a, l):
    return {"T1": a["lens_kl"][l], "T2": 1.0 - a["top1_match"][l],
            "CE": a["lens_kl"][l] + a["model_ent"]}


def targets_b(a, l):
    return {"S1": a["s_kl"][l], "S2": 1.0 - a["s_top1_match"][l], "SCE": a["s_kl"][l] + a["model_ent"]}


# ---------------------------------------------------------------- rule

def passes_at(g, rr, g_min, a_max):
    """G >= g_min with its interval above zero AND R_new/R(0) <= a_max with its interval below 1."""
    return bool(g[0] >= g_min and g[1] > 0 and rr[0] <= a_max and rr[2] < 1)


def rule_label(items, names):
    """items: (G, R_new/R(0)) per rule layer, each [point, lo, hi]."""
    n = [sum(passes_at(g, rr, *lev) for g, rr in items) for lev in LEVELS]
    lab = names[0] if n[0] >= 7 else names[1] if n[1] >= 7 else names[2]
    return lab, n


# ---------------------------------------------------------------- Part A

def part_a_layer(s0, fr, l, boot):
    fs, ff = layer_features(s0, l), layer_features(fr, l)
    ys, yf = targets_a(s0, l), targets_a(fr, l)
    every = np.ones(len(ys["T1"]), dtype=bool)
    n = len(yf["T1"])
    out = {}
    for t in TARGETS_A:
        scores, r2_in, thr = {}, {}, {}
        for name, cols in SETS.items():
            beta, r2_in[name] = fit(fs, cols, ys[t], every)
            scores[name] = predict(fs, cols, every, beta, {c: ff[c] for c in cols})
            if t == "T1" and name in ("BASE", "FULL"):
                s_in = predict(fs, cols, every, beta, {c: fs[c] for c in cols})
                thr[name] = float(s_in[kept_mask(s_in, Q0)].max())   # 20% of S0 scores exceed it
        scores["oracle"] = yf[t]
        y = yf[t]
        r0 = boot.mean(y, np.ones(n, dtype=bool))
        rq = {q: {name: boot.mean(y, kept_mask(s, q)) for name, s in scores.items()} for q in QS}
        res = {"R0": val(*r0)}
        res["R_ratio"] = {str(q): {nm: val(*ratio(rq[q][nm], r0)) for nm in RANKERS_A} for q in QS}
        res["R"] = {str(q): {nm: float(rq[q][nm][0]) for nm in RANKERS_A} for q in QS}
        res["G_FULL"] = {str(q): val(*gain(rq[q]["FULL"], rq[q]["BASE"])) for q in QS}
        res["G_BASE+D_h"] = {str(q): val(*gain(rq[q]["BASE+D_h"], rq[q]["BASE"])) for q in QS}
        res["R2_in_S0"] = r2_in
        if t == "T1":
            fz = {"threshold_S0": thr}
            rk = {}
            for name in ("BASE", "FULL"):
                kept = scores[name] <= thr[name]
                rk[name] = boot.mean(y, kept)
                fz[f"rejected_{name}"] = val(*boot.mean((~kept).astype(np.float64),
                                                        np.ones(n, dtype=bool)))
                fz[f"R_ratio_{name}"] = val(*ratio(rk[name], r0))
            fz["G_FULL"] = val(*gain(rk["FULL"], rk["BASE"]))
            res["frozen"] = fz
        out[t] = res
    return out


# ---------------------------------------------------------------- Part B

def crossfit(feats, cols, y, doc, fold, window=None):
    """Out-of-fold scores, as in a1_utility.part1_layer, with check 2."""
    n = len(y)
    pred = np.full(n, np.nan)
    scored_by = np.full(n, -1)
    r2_in = []
    for train, test, diagnostic in analysis_splits(doc, fold, window):
        k = diagnostic["fold"]
        assert not np.intersect1d(doc[train], doc[test]).size                       # check 2
        beta, r = fit(feats, cols, y, train)
        pred[test] = predict(feats, cols, train, beta, {c: feats[c][test] for c in cols})
        scored_by[test] = k
        r2_in.append(r)
    assert (scored_by == fold).all() and np.isfinite(pred).all()                     # check 2
    return pred, r2_in


def part_b_layer(fr, l, doc, fold, rand_score, boot):
    feats = features_b(fr, l)
    n = len(doc)
    out = {}
    for t, y in targets_b(fr, l).items():
        scores, r2_in = {}, {}
        for name, cols in SETS_B.items():
            scores[name], r2_in[name] = crossfit(feats, cols, y, doc, fold, window=fr["_window"])
        for name in SINGLES_B:
            scores[name] = feats[name]
        scores["random"] = rand_score
        scores["oracle"] = y
        r0 = boot.mean(y, np.ones(n, dtype=bool))
        rq = {q: {name: boot.mean(y, kept_mask(s, q)) for name, s in scores.items()} for q in QS}
        res = {"R0": val(*r0)}
        res["R_ratio"] = {str(q): {nm: val(*ratio(rq[q][nm], r0)) for nm in RANKERS_B} for q in QS}
        res["R"] = {str(q): {nm: float(rq[q][nm][0]) for nm in RANKERS_B} for q in QS}
        for new in ("FULL1", "BASE1+D_h", "FULL1(raw_spread)"):
            res[f"G_{new}"] = {str(q): val(*gain(rq[q][new], rq[q]["BASE1"])) for q in QS}
        gap = {}
        for q in QS:
            b, f, o = rq[q]["BASE1"], rq[q]["FULL1"], rq[q]["oracle"]
            gap[str(q)] = val((b[0] - f[0]) / (b[0] - o[0]), (b[1] - f[1]) / (b[1] - o[1]))
        res["gap_closed"] = gap
        res["R2_oof"] = {nm: val(*boot.r2(y, scores[nm])) for nm in ("BASE1", "FULL1")}
        res["R2_in"] = r2_in
        out[t] = res
    out["descriptive"] = dict(
        mean_s_kl=float(fr["s_kl"][l].mean()), mean_ens_kl=float(fr["lens_kl"][l].mean()),
        spearman_s_ent_U_ale=float(spearmanr(fr["s_ent"][l], fr["ale"][l])[0]),
        spearman_s_kl_ens_kl=float(spearmanr(fr["s_kl"][l], fr["lens_kl"][l])[0]))
    return out


# ---------------------------------------------------------------- checks 3-5

def run_checks(res_a, res_b, res_reg):
    margins = []
    for l in LAYERS:
        for t in TARGETS_A:                                                          # Part A
            r = res_a[l][t]
            for q in QS:
                rq = r["R"][str(q)]
                for nm in RANKERS_A:
                    assert rq["oracle"] <= rq[nm], ("check 3", "A", l, t, q, nm, rq["oracle"], rq[nm])
            for small, big in NESTED_A:
                rs, rb = r["R2_in_S0"][small], r["R2_in_S0"][big]
                assert rb >= rs - R2_TOL, ("check 5", "A", l, t, small, big, rs, rb)
                margins.append(rb - rs)
        for t in TARGETS_B:                                                          # Part B
            r = res_b[l][t]
            for q in QS:
                rq = r["R"][str(q)]
                for nm in RANKERS_B:
                    assert rq["oracle"] <= rq[nm], ("check 3", "B", l, t, q, nm, rq["oracle"], rq[nm])
                if t == "S1":
                    x = r["R_ratio"][str(q)]["random"][0]
                    assert abs(x - 1) <= 0.05, ("check 4", l, q, x)
            for small, big in NESTED_B:
                for k, (rs, rb) in enumerate(zip(r["R2_in"][small], r["R2_in"][big])):
                    assert rb >= rs - R2_TOL, ("check 5", "B", l, t, k, small, big, rs, rb)
                    margins.append(rb - rs)
        for t, r in res_reg[l].items():                                              # Part B, registered
            for q in QS:
                rq = r["R"][str(q)]
                for nm in rq:
                    assert rq["oracle"] <= rq[nm], ("check 3", "B reg", l, t, q, nm, rq["oracle"], rq[nm])
            for small, big in NESTED_REG:
                for k, (rs, rb) in enumerate(zip(r["R2_in"][small], r["R2_in"][big])):
                    assert rb >= rs - R2_TOL, ("check 5", "B reg", l, t, k, small, big, rs, rb)
                    margins.append(rb - rs)
    return min(margins)


# ---------------------------------------------------------------- printing

def flags(g, rr):
    return " ".join("pass" if passes_at(g, rr, *lev) else "  - " for lev in LEVELS)


def print_label(desc, items, names, width=62):
    lab, n = rule_label(items, names)
    print(f"  {desc:{width}s} {lab} ({n[0]:2d}/13 pass at (0.05, 0.95), {n[1]:2d}/13 at (0.02, 0.98))"
          f"  G: " + " ".join(f"{g[0]:+.3f}" for g, _ in items))
    return dict(label=lab, n_pass_005_095=n[0], n_pass_002_098=n[1], G=[g for g, _ in items],
                R_ratio_new=[rr for _, rr in items])


def fmt_r(r):
    return f"{r[0]:.3f}[{r[1]:.3f},{r[2]:.3f}]"


def print_part_a(res_a):
    print("\nPART A — the registered flag fitted on all S0 positions, applied unchanged to the fresh "
          "positions; target T1 = KL(model ‖ ensemble)")
    print("  R(0.20)/R(0) per ranker | R_FULL(0.20)/R(0) [95%] | G = 1 - R_FULL/R_BASE [95%] at "
          "q = 0.10, 0.20, 0.30 | Rule A pass at q = 0.20, (0.05, 0.95) and (0.02, 0.98)")
    short = {"BASE": "BASE", "FULL": "FULL", "BASE+D_h": "B+Dh", "oracle": "orac"}
    head = f"{'l':>3s} " + " ".join(f"{short[n]:>6s}" for n in RANKERS_A)
    head += f" | {'R_FULL/R0':>19s} | " + " ".join(f"{'G(' + str(q) + ')':>22s}" for q in QS)
    print(head + " | pass")
    for l in LAYERS:
        r = res_a[l]["T1"]
        rr = r["R_ratio"]["0.2"]
        row = f"{l:3d} " + " ".join(f"{rr[n][0]:6.3f}" for n in RANKERS_A)
        row += f" | {fmt_r(rr['FULL']):>19s} | " + " ".join(f"{fmt_g(r['G_FULL'][str(q)]):>22s}" for q in QS)
        print(row + " | " + flags(r["G_FULL"]["0.2"], rr["FULL"]))
    print("\nPart A label:")
    items = [(res_a[l]["T1"]["G_FULL"]["0.2"], res_a[l]["T1"]["R_ratio"]["0.2"]["FULL"]) for l in LAYERS]
    return print_label("primary: T1, q = 0.20, FULL vs BASE", items, LABELS_A)


def print_part_b(res_b):
    print("\nPART B — against a single translator; fresh positions only, five folds by document; "
          "target S1 = KL(model ‖ single-translator reading)")
    print("  R(0.20)/R(0) per ranker | R_FULL1(0.20)/R(0) [95%] | G = 1 - R_FULL1/R_BASE1 [95%] at "
          "q = 0.10, 0.20, 0.30 | gap closed at q = 0.10, 0.20, 0.30 | out-of-fold R^2 BASE1, FULL1 | "
          "Rule B pass at q = 0.20, (0.05, 0.95) and (0.02, 0.98)")
    shown = ("BASE1", "FULL1", "BASE1+D_h") + SINGLES_B + ("random", "oracle")
    short = {"BASE1": "BASE1", "FULL1": "FULL1", "BASE1+D_h": "B1+Dh", "s_ent": "s_ent",
             "leverage": "lev", "U_epi": "Uepi", "D_h": "D_h", "random": "rand", "oracle": "orac"}
    head = f"{'l':>3s} " + " ".join(f"{short[n]:>6s}" for n in shown)
    head += f" | {'R_FULL1/R0':>19s} | " + " ".join(f"{'G(' + str(q) + ')':>22s}" for q in QS)
    head += " | " + " ".join(f"{'gap' + str(q):>8s}" for q in QS) + f" | {'R2 B1':>7s} {'R2 F1':>7s}"
    print(head + " | pass")
    for l in LAYERS:
        r = res_b[l]["S1"]
        rr = r["R_ratio"]["0.2"]
        row = f"{l:3d} " + " ".join(f"{rr[n][0]:6.3f}" for n in shown)
        row += f" | {fmt_r(rr['FULL1']):>19s} | " + " ".join(f"{fmt_g(r['G_FULL1'][str(q)]):>22s}" for q in QS)
        row += " | " + " ".join(f"{r['gap_closed'][str(q)][0]:+8.3f}" for q in QS)
        row += f" | {r['R2_oof']['BASE1'][0]:7.4f} {r['R2_oof']['FULL1'][0]:7.4f}"
        print(row + " | " + flags(r["G_FULL1"]["0.2"], rr["FULL1"]))
    print("\nPart B label:")
    items = [(res_b[l]["S1"]["G_FULL1"]["0.2"], res_b[l]["S1"]["R_ratio"]["0.2"]["FULL1"]) for l in LAYERS]
    return print_label("primary: S1, q = 0.20, FULL1 vs BASE1", items, LABELS_B)


def print_comparison(title, res, t, q, new, base, gkey, names):
    """A secondary table: one row per layer, then its label line."""
    print(f"\n{title}")
    print(f"  R_{base}({q})/R(0) | R_{new}({q})/R(0) [95%] | R_oracle({q})/R(0) | "
          f"G = 1 - R_{new}/R_{base} [95%] | pass at (0.05, 0.95), (0.02, 0.98)")
    items = []
    for l in LAYERS:
        r = res[l][t]
        rr = r["R_ratio"][str(q)]
        g = r[gkey][str(q)]
        items.append((g, rr[new]))
        print(f"  {l:3d} {rr[base][0]:7.3f} | {fmt_r(rr[new]):>19s} | {rr['oracle'][0]:7.3f} | "
              f"{fmt_g(g):>22s} | {flags(g, rr[new])}")
    return print_label(f"secondary: {title}", items, names, width=0)


def print_frozen(res_a):
    title = "Part A, frozen threshold: T1, score above the 20% S0 threshold rejected, FULL vs BASE"
    print(f"\n{title}")
    print("  threshold BASE, FULL (S0 in-sample) | share rejected BASE, FULL | R(kept)/R(all) BASE, "
          "FULL [95%] | G = 1 - R_FULL(kept)/R_BASE(kept) [95%] | pass at (0.05, 0.95), (0.02, 0.98)")
    items = []
    for l in LAYERS:
        fz = res_a[l]["T1"]["frozen"]
        g, rr = fz["G_FULL"], fz["R_ratio_FULL"]
        items.append((g, rr))
        print(f"  {l:3d} {fz['threshold_S0']['BASE']:9.4f} {fz['threshold_S0']['FULL']:9.4f} | "
              f"{fz['rejected_BASE'][0]:6.3f} {fz['rejected_FULL'][0]:6.3f} | "
              f"{fmt_r(fz['R_ratio_BASE']):>19s} {fmt_r(rr):>19s} | {fmt_g(g):>22s} | {flags(g, rr)}")
    return print_label(f"secondary: {title}", items, LABELS_A, width=0)


def print_descriptive(res_b):
    print("\nPart B, descriptive: mean s_kl | mean ensemble KL | Spearman(s_ent, U_ale) | "
          "Spearman(s_kl, ensemble KL)")
    for l in LAYERS:
        d = res_b[l]["descriptive"]
        print(f"  {l:3d} {d['mean_s_kl']:9.4f} | {d['mean_ens_kl']:9.4f} | "
              f"{d['spearman_s_ent_U_ale']:+7.3f} | {d['spearman_s_kl_ens_kl']:+7.3f}")


def clean(x):
    """NaN and infinities -> None, numpy scalars -> Python, recursively."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", default="results/phaseA/a1_fresh_measures.npz")
    ap.add_argument("--s0-dir", default="results/phaseA",
                    help="holds s0_measures.npz, s0_leverage.npz, token_counts_fit_docs.npy")
    ap.add_argument("--json", default="revision_results/splits/a1_fresh.json")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    hashes = {"a1_fresh_analysis": sha(__doc__),
              "a1_fresh_measure": sha(docstring_of(os.path.join(here, "a1_fresh_measure.py"))),
              "a1_utility": sha(U.__doc__)}
    print("docstring sha256: " + ", ".join(f"{k} {v}" for k, v in hashes.items()))

    U.RESULTS = args.s0_dir                         # load_natural() reads from this directory
    s0, s0_doc, s0_layers = load_natural()
    s0["model_ent"] = np.load(f"{args.s0_dir}/s0_measures.npz")["model_ent"].astype(np.float64)
    assert all(l in s0_layers for l in LAYERS)
    counts = np.load(f"{args.s0_dir}/token_counts_fit_docs.npy")
    fr, doc, window = load_fresh(args.fresh, counts)

    # check 1
    assert not np.intersect1d(window, s0["_window"]).size, "S0 and fresh contextual windows overlap"
    assert not np.isin(doc, np.unique(s0_doc)).any(), "check 1: a fresh document id occurs in S0"
    assert (window >= FIRST_FRESH).all(), "check 1: a fresh window index is below 1152"

    n, n_docs = len(doc), len(np.unique(doc))
    print(f"{n} fresh positions from {n_docs} documents ({len(np.unique(window))} windows, "
          f"{int(window.min())}-{int(window.max())}); frozen flag fitted on {len(s0_doc)} S0 positions "
          f"from {len(np.unique(s0_doc))} documents; layers 8-20; q in {list(QS)}")

    boot = doc_weights(doc)                         # fresh documents, seed 0, 500 resamples
    fold = make_folds(doc)
    rand_score = np.random.default_rng(1).random(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        res_a = {l: part_a_layer(s0, fr, l, boot) for l in LAYERS}
        res_b = {l: part_b_layer(fr, l, doc, fold, rand_score, boot) for l in LAYERS}
        res_reg = {l: part1_layer(fr, l, doc, fold, rand_score, boot) for l in LAYERS}
    min_margin = run_checks(res_a, res_b, res_reg)
    print(f"checks 1-5 passed (smallest in-sample R^2 margin, fuller - nested baseline: {min_margin:.3e})")

    labels = {}
    labels["A primary"] = print_part_a(res_a)
    labels["B primary"] = print_part_b(res_b)

    print("\n================ secondary ================")
    sec_a = [("Part A, T1, q = 0.10, FULL vs BASE", "T1", 0.1, "FULL", "BASE", "G_FULL"),
             ("Part A, T1, q = 0.30, FULL vs BASE", "T1", 0.3, "FULL", "BASE", "G_FULL"),
             ("Part A, T1, q = 0.20, BASE+D_h vs BASE", "T1", 0.2, "BASE+D_h", "BASE", "G_BASE+D_h"),
             ("Part A, T2 = top-1 mismatch, q = 0.20, FULL vs BASE", "T2", 0.2, "FULL", "BASE", "G_FULL"),
             ("Part A, CE = KL + model entropy, q = 0.20, FULL vs BASE", "CE", 0.2, "FULL", "BASE",
              "G_FULL")]
    for title, t, q, new, base, gkey in sec_a:
        labels[title] = print_comparison(title, res_a, t, q, new, base, gkey, LABELS_A)
    title = "Part A, frozen threshold"
    labels[title] = print_frozen(res_a)

    sec_b = [("Part B, S1, q = 0.20, BASE1+D_h vs BASE1", "S1", 0.2, "BASE1+D_h", "BASE1",
              "G_BASE1+D_h"),
             ("Part B, S1, q = 0.10, FULL1 vs BASE1", "S1", 0.1, "FULL1", "BASE1", "G_FULL1"),
             ("Part B, S1, q = 0.30, FULL1 vs BASE1", "S1", 0.3, "FULL1", "BASE1", "G_FULL1"),
             ("Part B, single top-1 mismatch, q = 0.20, FULL1 vs BASE1", "S2", 0.2, "FULL1", "BASE1",
              "G_FULL1"),
             ("Part B, single cross-entropy = s_kl + model entropy, q = 0.20, FULL1 vs BASE1", "SCE",
              0.2, "FULL1", "BASE1", "G_FULL1"),
             ("Part B, S1, q = 0.20, FULL1 with raw_spread in place of D_h vs BASE1", "S1", 0.2,
              "FULL1(raw_spread)", "BASE1", "G_FULL1(raw_spread)")]
    for title, t, q, new, base, gkey in sec_b:
        labels[title] = print_comparison(title, res_b, t, q, new, base, gkey, LABELS_B)
    title = "Part B, registered BASE / FULL / T1 of a1_utility.py cross-fitted on the fresh positions, q = 0.20"
    labels[title] = print_comparison(title, res_reg, "T1", 0.2, "FULL", "BASE", "G_FULL", LABELS_B)
    print_descriptive(res_b)

    diagnostics = fold_diagnostics(doc, window, fold)
    write_diagnostics(str(Path(args.json).with_suffix(".folds.json")), diagnostics)
    out = dict(fold_diagnostics=diagnostics, docstring_sha256=hashes, n=n, n_docs=n_docs, n_windows=len(np.unique(window)),
               n_s0=len(s0_doc), layers=LAYERS, qs=list(QS), levels=[list(x) for x in LEVELS],
               min_r2_margin=min_margin, labels=labels,
               part_a={str(l): res_a[l] for l in LAYERS}, part_b={str(l): res_b[l] for l in LAYERS},
               part_b_registered={str(l): res_reg[l] for l in LAYERS})
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as f:
        json.dump(clean(out), f, indent=1, allow_nan=False)
    print(f"\nwritten {args.json}")


if __name__ == "__main__":
    main()
