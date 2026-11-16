"""A1, the model's own error — can quantities at layer l flag where pythia-410m's output will be wrong?

SPEC AND RULES — fixed 2026-11-16 at 20:35. Open question 2 of docs/12-negative-methods-note.md:
the norm of the estimate and the ensemble's disagreement carry information at layer l about how
certain the model will be at its output, beyond the lens's own entropy (§3.7). This asks whether
that is usable: as an early flag, from layer-l quantities only, of positions where the MODEL's
top-1 prediction of the next token is wrong. No analysis of the model's own error (model_ok,
model_nll) against these features has been run before; the data exist (results/phaseA/
a1_fresh_measures.npz, a1_norm_measures.npz) and were used before only with lens-error targets.
The implementer must not edit this docstring, must test the script on synthetic data (cases
below) before running it on the real data, and must not change it after seeing real output
except to fix a crash (and then must say what changed). The script prints, as its first line,
hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16], then the docstring hashes of
a1_fresh_analysis.py, a1_utility.py and a1_norm_analysis.py.

Everything not restated is as in Part R of experiments/a1_norm_analysis.py and IMPORTED from it
and from a1_utility.py / a1_fresh_analysis.py, not re-implemented: load_fresh, load_new (ridge
part), features_b, the feature transform, the design (intercept; v, v², v³; pairwise products),
fit, predict, kept_mask, selective risk R(q), gain G(q) = 1 - R_new(q)/R_base(q), the document
bootstrap of the new positions (500 resamples, seed 0, kept sets held fixed), passes_at, the
levels strong (0.05, 0.95) and weak (0.02, 0.98), counts_of, label3, label4. q = 0.20 primary;
0.10 and 0.30 secondary. Layers 8-20; a label needs 7 of the 13 layers.

Data and fitting (frozen, as Part R): fit every risk model per layer on ALL positions of
a1_fresh_measures.npz (with their values for the feature transform) and apply it unchanged to
the 21,216 positions of a1_norm_measures.npz, which come from documents nothing had read. Only
the ridge lens's quantities are used.

Target (primary): E = 1 - model_ok, the model's top-1 prediction of the next token is wrong
(model_ok as recorded by a1_fresh_measure.py / a1_norm_measure.py: argmax of the model's output
== the next token). R(q) is then the model's error rate among the kept positions.
Feature sets (Part R's):
  BASE1        s_ent, s_pmax, s_margin, leverage, log1p(count of the current token)
  BASE1+norm   BASE1 + s_est_norm
  FULL1        BASE1 + U_epi, U_epi/U_tot, D_h, D_z
  FULL1+norm   FULL1 + s_est_norm
Each risk model is fitted to E (least squares on the design, as Part R fits s_kl).

RULE M-i, the norm: BASE1+norm against BASE1. "confirmed" / "weakly confirmed" / "not
  confirmed" (label3, strong / weak level at >= 7 of 13 layers).
RULE M-ii, the ensemble beyond the norm: FULL1+norm against BASE1+norm. label4: "the ensemble
  adds beyond the norm" / "adds a little beyond the norm" / "adds nothing material" (the 95%
  interval of G(0.20) has its upper end below 5% at >= 7 layers) / "unresolved".
RULE M-iii, the ensemble without the norm: FULL1 against BASE1. label3: "useful" / "weak" /
  "nothing".
Every pass already carries the absolute condition of method note 4.4 (R_new(0.20)/R(0) <= 0.95,
or 0.98 for weak, with the interval below 1).

Reading (registered).
  - M-i "confirmed": the norm at layer l carries information about where the model's output
    will be wrong beyond the single translator's confidence, usable at fixed coverage. M-i "not
    confirmed": open question 2 gets "not usable as a flag of the model's error, at this
    criterion".
  - M-ii and M-iii are read as in Part R: what the ensemble adds, with and without the norm.
  - Whatever the labels: one model (pythia-410m), one lens (ridge, K = 16), Pile text, top-1
    error as the target. No comparison is made with established early-exit or error predictors
    (for example a probe trained on h_l to predict the model's error), so nothing here says the
    flag is competitive with them; the hidden states needed for that are not stored.
Expected before the run: BASE1 alone already flags much of the error (the lens's confidence at
a late layer tracks the model's); M-i "weakly confirmed" or "not confirmed"; M-ii "adds nothing
material"; M-iii "weak" or "nothing".

Secondary (same definitions, no labels): q = 0.10 and 0.30 for the three comparisons; the
target model_nll (the model's log loss on the next token) for the three comparisons at q = 0.20;
references at q = 0.20 on the new positions — the oracle (E itself), a random score
(np.random.default_rng(1)), s_est_norm used raw (lowest norm = riskiest), and the LATE
REFERENCE, the model's own output entropy (available only after the full forward pass; it shows
how much of the attainable reduction a layer-l flag reaches: report R(0.20)/R(0) for it and the
share (R(0) - R_X(0.20)) / (R(0) - R_late(0.20)) for the four sets).
Descriptive, the certainty itself: fit BASE1, BASE1+norm and FULL1+norm to model_ent (the
model's output entropy) on a1_fresh, apply frozen, report the Spearman correlation of the
prediction with model_ent on the new positions, per layer, with document-bootstrap intervals.

Synthetic tests before the real run, each must give the intended labels: (1) E planted on the
norm only -> M-i "confirmed", M-ii "adds nothing material"; (2) E planted on D_h only, norm
irrelevant -> M-i "not confirmed", M-ii "adds beyond the norm", M-iii "useful"; (3) E
independent of every feature -> M-i "not confirmed", M-ii "adds nothing material" or
"unresolved", M-iii "nothing".

Run on CPU, `nice -n 10`, threads <= 16, no model is loaded. Outputs:
results/phaseA/a1_model_flag.log, results/phaseA/a1_model_flag.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
from scipy.stats import rankdata, spearmanr

import a1_fresh_analysis as F
import a1_norm_analysis as N
import a1_utility as U
from a1_fresh_analysis import clean, features_b, fmt_r, load_fresh
from a1_norm_analysis import COMP_R, LAYERS, SETS_R, counts_of, flags, label3, label4, load_new, pad, \
    summarise
from a1_utility import QS, R2_TOL, doc_weights, fit, fmt_g, kept_mask, predict, val

Q0 = 0.20
NEED = 7
MAIN = ("BASE1", "BASE1+norm", "FULL1", "FULL1+norm")
SETS = {k: SETS_R[k] for k in MAIN}                     # Part R's four sets
COMP = {"M-i": COMP_R["R-i"], "M-ii": COMP_R["R-ii"], "M-iii": COMP_R["R-iii"]}
LABELS = {"M-i": (N.LABELS_RI, label3),
          "M-ii": (("the ensemble adds beyond the norm", "adds a little beyond the norm",
                    "adds nothing material", "unresolved"), label4),
          "M-iii": (("useful", "weak", "nothing"), label3)}
RANKERS = MAIN + ("norm_raw", "random", "late", "oracle")
RANKERS_NLL = MAIN + ("oracle",)
NESTED = (("BASE1", "BASE1+norm"), ("BASE1+norm", "FULL1+norm"), ("BASE1", "FULL1"), ("FULL1", "FULL1+norm"))
DESC_SETS = ("BASE1", "BASE1+norm", "FULL1+norm")


def sha(doc):
    return hashlib.sha256(doc.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- data

def add_model(a, path):
    """model_ok, model_nll (and model_ent, already there) per position, from the npz."""
    z = np.load(path)
    for k in ("model_ok", "model_nll", "model_ent"):
        a[k] = z[k].astype(np.float64)
    assert set(np.unique(a["model_ok"])) <= {0.0, 1.0}
    a["E"] = 1.0 - a["model_ok"]
    return a


def load_real(args):
    counts = np.load(args.counts)
    fr, fr_doc, fr_window = load_fresh(args.fresh, counts)
    fr["s_est_norm"] = pad(np.load(args.fresh)["s_est_norm"], LAYERS)
    fr = add_model(fr, args.fresh)
    nw, _kl, doc, window, cfg = load_new(args.new, counts)       # ridge part only is used
    nw = add_model(nw, args.new)
    assert cfg["first_doc"] == N.FIRST_DOC
    return fr, fr_doc, nw, doc, window, cfg


def synthetic(case, seed, n=21216, n_docs=400):
    """Features independent of each other; E planted on a latent that the norm (case 1) or D_h (case 2)
    reads at every layer, or on nothing (case 3)."""
    rng = np.random.default_rng(seed)
    doc = np.sort(rng.integers(0, n_docs, n))
    a = {}
    nl = LAYERS[-1] + 1
    lat = rng.standard_normal(n)
    for k in ("ale", "pmax", "leverage", "d_z", "s_ent", "s_pmax", "s_margin", "raw_spread", "lens_kl",
              "top1_match", "e_h", "s_kl", "s_top1_match"):
        a[k] = pad(rng.random((len(LAYERS), n)), LAYERS, nl)
    a["tot"] = pad(1 + rng.random((len(LAYERS), n)), LAYERS, nl)
    a["epi"] = a["tot"] * pad(rng.random((len(LAYERS), n)), LAYERS, nl)
    noise = lambda: pad(rng.standard_normal((len(LAYERS), n)), LAYERS, nl)
    a["s_est_norm"] = 10 + noise()
    a["d_h"] = noise()
    if case == 1:
        a["s_est_norm"] = a["s_est_norm"] + lat[None] * 1.0           # low norm = latent low
        logit = -0.3 - 1.5 * lat
    elif case == 2:
        a["d_h"] = a["d_h"] + lat[None] * 1.0                           # high D_h = latent high
        logit = -0.3 + 1.5 * lat
    else:
        logit = np.full(n, -0.3)
    a["log_count"] = rng.standard_normal(n)
    e = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.float64)
    a["model_ok"] = 1 - e
    a["E"] = e
    a["model_nll"] = e * rng.exponential(3.0, n) + rng.exponential(0.5, n)
    a["model_ent"] = 5 + logit + rng.standard_normal(n)         # higher where error is likelier
    return a, doc


# ---------------------------------------------------------------- per layer

def fit_apply(ff, fn, y_fit, cols):
    every = np.ones(len(y_fit), dtype=bool)                  # all a1_fresh positions
    beta, r2 = fit(ff, cols, y_fit, every)
    s = predict(ff, cols, every, beta, {c: fn[c] for c in cols})
    assert s.shape == fn[cols[0]].shape and np.isfinite(s).all()
    return s, r2


def share(r0, rx, rl):
    """(R(0) - R_X(0.20)) / (R(0) - R_late(0.20)), point and resamples."""
    return (r0[0] - rx[0]) / (r0[0] - rl[0]), (r0[1] - rx[1]) / (r0[1] - rl[1])


def boot_spearman(boot, a, b):
    """Spearman on each document resample (exact multiset of positions)."""
    point = float(spearmanr(a, b)[0])
    wpos = boot.w[:, boot.unit].astype(np.int64)
    idx_all = np.arange(len(a))
    out = np.empty(len(wpos))
    for i, w in enumerate(wpos):
        idx = np.repeat(idx_all, w)
        out[i] = np.corrcoef(rankdata(a[idx]), rankdata(b[idx]))[0, 1]
    return val(point, out)


def layer(fr, nw, l, boot, rand_score):
    ff, fn = features_b(fr, l), features_b(nw, l)
    ff["s_est_norm"], fn["s_est_norm"] = fr["s_est_norm"][l], nw["s_est_norm"][l]
    n = len(nw["E"])
    every = np.ones(n, dtype=bool)
    res = {}
    # primary target E
    y = nw["E"]
    scores, r2 = {}, {}
    for name, cols in SETS.items():
        scores[name], r2[name] = fit_apply(ff, fn, fr["E"], cols)
    scores["norm_raw"] = -nw["s_est_norm"][l]                  # lowest norm = riskiest
    scores["random"] = rand_score
    scores["late"] = nw["model_ent"]                           # the model's own output entropy
    scores["oracle"] = y
    res["E"] = summarise(y, scores, RANKERS, COMP, boot)
    res["E"]["R2_in_fresh"] = r2
    r0 = boot.mean(y, every)
    rq = {nm: boot.mean(y, kept_mask(scores[nm], Q0)) for nm in MAIN + ("late",)}
    res["E"]["share_of_late"] = {nm: val(*share(r0, rq[nm], rq["late"])) for nm in MAIN}
    # secondary target model_nll
    y = nw["model_nll"]
    sc, r2 = {}, {}
    for name, cols in SETS.items():
        sc[name], r2[name] = fit_apply(ff, fn, fr["model_nll"], cols)
    sc["oracle"] = y
    res["nll"] = summarise(y, sc, RANKERS_NLL, COMP, boot)
    res["nll"]["R2_in_fresh"] = r2
    # descriptive: model_ent
    res["ent_spearman"] = {}
    for name in DESC_SETS:
        s, _ = fit_apply(ff, fn, fr["model_ent"], SETS[name])
        res["ent_spearman"][name] = boot_spearman(boot, s, nw["model_ent"])
    return res


def run_checks(res):
    for l in LAYERS:
        for tgt, rankers in (("E", RANKERS), ("nll", RANKERS_NLL)):
            r = res[l][tgt]
            for q in QS:
                rq = r["R"][str(q)]
                for nm in rankers:
                    assert rq["oracle"] <= rq[nm] + 1e-12, ("oracle", tgt, l, q, nm)
            for small, big in NESTED:
                assert r["R2_in_fresh"][big] >= r["R2_in_fresh"][small] - R2_TOL, ("nested", tgt, l, small, big)
        for q in QS:
            x = res[l]["E"]["R_ratio"][str(q)]["random"][0]
            assert abs(x - 1) <= 0.05, ("random", l, q, x)


# ---------------------------------------------------------------- printing

def items_of(res, tgt, c, q="0.2"):
    new = COMP[c][0]
    return [(res[l][tgt]["G"][c][q], res[l][tgt]["R_ratio"][q][new]) for l in LAYERS]


def print_primary(res):
    print("\nPRIMARY — target E = 1 - model_ok; four risk models fitted on all a1_fresh positions, applied "
          "unchanged to the new positions; q = 0.20")
    print("  R(0.20)/R(0): BASE1, BASE1+norm, FULL1, FULL1+norm, oracle | for each of M-i (BASE1+norm vs "
          "BASE1), M-ii (FULL1+norm vs BASE1+norm), M-iii (FULL1 vs BASE1): R_new(0.20)/R(0) [95%], "
          "G(0.20) [95%], pass (0.05, 0.95) (0.02, 0.98)")
    for l in LAYERS:
        r = res[l]["E"]
        rr = r["R_ratio"]["0.2"]
        row = f"{l:3d} " + " ".join(f"{rr[nm][0]:6.3f}" for nm in MAIN + ("oracle",))
        for c, (new, _) in COMP.items():
            g = r["G"][c]["0.2"]
            row += f" | {c}: {fmt_r(rr[new]):>19s} {fmt_g(g):>22s} {flags(g, rr[new]):>9s}"
        print(row)
    labels = {}
    print(f"\nlabels (q = 0.20, {len(LAYERS)} layers, {NEED} needed):")
    for c, (names, fn) in LABELS.items():
        items = items_of(res, "E", c)
        lab, cnt = fn(items, names, NEED)
        labels[c] = dict(label=lab, counts=cnt, G=[g for g, _ in items], R_ratio_new=[rr for _, rr in items])
        print(f"  RULE {c:6s} {COMP[c][0]} vs {COMP[c][1]}: \"{lab}\"  (pass strong {cnt['strong']}/13, "
              f"weak {cnt['weak']}/13; interval excludes 5% at {cnt['excl5']}/13, 2% at {cnt['excl2']}/13)"
              f"  G: " + " ".join(f"{g[0]:+.3f}" for g, _ in items))
    return labels


def print_secondary(res):
    out = {}
    print("\nSecondary, target E: G(q) [95%] at q = 0.10, 0.20, 0.30 and pass at (0.05, 0.95) (0.02, 0.98)"
          " — no labels")
    for c, (new, base) in COMP.items():
        print(f"  {c}: {new} vs {base}")
        for l in LAYERS:
            row = f"    {l:3d}"
            for q in QS:
                g, rr = res[l]["E"]["G"][c][str(q)], res[l]["E"]["R_ratio"][str(q)][new]
                row += f" | q={q}: {fmt_g(g):>22s} {flags(g, rr)}"
            print(row)
        out[c] = {str(q): counts_of(items_of(res, "E", c, str(q))) for q in QS}
        print("    counts (strong, weak, interval excludes 5%, excludes 2%): " +
              "; ".join(f"q={q}: {out[c][str(q)]['strong']}, {out[c][str(q)]['weak']}, "
                        f"{out[c][str(q)]['excl5']}, {out[c][str(q)]['excl2']}" for q in QS))
    out_nll = {}
    print("\nSecondary, target model_nll, q = 0.20: R(0.20)/R(0) BASE1, BASE1+norm, FULL1, FULL1+norm, oracle"
          " | G(0.20) [95%] and pass for M-i, M-ii, M-iii — no labels")
    for l in LAYERS:
        r = res[l]["nll"]
        rr = r["R_ratio"]["0.2"]
        row = f"  {l:3d} " + " ".join(f"{rr[nm][0]:6.3f}" for nm in MAIN + ("oracle",))
        for c, (new, _) in COMP.items():
            g = r["G"][c]["0.2"]
            row += f" | {c}: {fmt_g(g):>22s} {flags(g, rr[new])}"
        print(row)
    for c in COMP:
        out_nll[c] = counts_of(items_of(res, "nll", c))
        print(f"  {c} counts (strong, weak, excl 5%, excl 2%): {out_nll[c]['strong']}, {out_nll[c]['weak']}, "
              f"{out_nll[c]['excl5']}, {out_nll[c]['excl2']}")
    print("\nReferences, target E, q = 0.20 on the new positions: R(0) | R(0.20)/R(0) [95%] for oracle, random, "
          "s_est_norm raw (lowest = riskiest), LATE (model_ent)")
    for l in LAYERS:
        r = res[l]["E"]
        rr = r["R_ratio"]["0.2"]
        print(f"  {l:3d} {r['R0'][0]:.4f} | " + " ".join(f"{fmt_r(rr[nm]):>19s}"
                                                           for nm in ("oracle", "random", "norm_raw", "late")))
    print("\nShare of the late reference reached, (R(0) - R_X(0.20)) / (R(0) - R_late(0.20)) [95%]: "
          + ", ".join(MAIN))
    for l in LAYERS:
        s = res[l]["E"]["share_of_late"]
        print(f"  {l:3d} " + " ".join(f"{fmt_r(s[nm]):>22s}" for nm in MAIN))
    print("\nDescriptive: Spearman of the prediction (fitted to model_ent on a1_fresh, applied frozen) with "
          "model_ent on the new positions [95%]: " + ", ".join(DESC_SETS))
    for l in LAYERS:
        s = res[l]["ent_spearman"]
        print(f"  {l:3d} " + " ".join(f"{fmt_r(s[nm]):>22s}" for nm in DESC_SETS))
    return dict(E_counts=out, nll_counts=out_nll)


# ---------------------------------------------------------------- main

def analyse(fr, nw, doc):
    boot = doc_weights(doc)                              # new documents, seed 0, 500 resamples
    rand_score = np.random.default_rng(1).random(len(doc))
    with np.errstate(divide="ignore", invalid="ignore"):
        res = {l: layer(fr, nw, l, boot, rand_score) for l in LAYERS}
    run_checks(res)
    print("checks passed: oracle <= every ranker; random R(q)/R(0) within 0.05 of 1; nested in-sample R^2")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="results/phaseA/a1_norm_measures.npz")
    ap.add_argument("--fresh", default="results/phaseA/a1_fresh_measures.npz")
    ap.add_argument("--counts", default="results/phaseA/token_counts_fit_docs.npy")
    ap.add_argument("--json", default="results/phaseA/a1_model_flag.json")
    ap.add_argument("--synthetic", type=int, choices=(1, 2, 3), default=None,
                    help="run synthetic test case 1, 2 or 3 (no real data read)")
    args = ap.parse_args()
    t0 = time.time()

    here = os.path.dirname(os.path.abspath(__file__))
    hashes = {"a1_model_flag": sha(__doc__), "a1_fresh_analysis": sha(F.__doc__), "a1_utility": sha(U.__doc__),
              "a1_norm_analysis": sha(N.docstring_of(os.path.join(here, "a1_norm_analysis.py")))}
    print("docstring sha256: " + ", ".join(f"{k} {v}" for k, v in hashes.items()))

    if args.synthetic:
        fr, _ = synthetic(args.synthetic, seed=100 + args.synthetic)
        nw, doc = synthetic(args.synthetic, seed=200 + args.synthetic)
        fr_doc, window, cfg = None, None, None
        print(f"SYNTHETIC case {args.synthetic}: {len(doc)} positions, {len(np.unique(doc))} documents")
    else:
        fr, fr_doc, nw, doc, window, cfg = load_real(args)
        print(f"fit: {len(fr_doc)} a1_fresh positions from {len(np.unique(fr_doc))} documents")
        print(f"new positions: {len(doc)} from {len(np.unique(doc))} documents ({len(np.unique(window))} windows); "
              f"config first_doc = {cfg['first_doc']}; layers 8-20; q in {list(QS)}")
    print(f"model error rate E: a1_fresh {fr['E'].mean():.4f}, new {nw['E'].mean():.4f}")

    res = analyse(fr, nw, doc)
    labels = print_primary(res)
    print("\n================ secondary ================")
    sec = print_secondary(res)

    out = dict(docstring_sha256=hashes, synthetic_case=args.synthetic, n_new=len(doc),
               n_docs_new=len(np.unique(doc)), n_fresh=len(fr["E"]), config_new=cfg, layers=LAYERS,
               qs=list(QS), levels=[list(x) for x in F.LEVELS], mean_E_fresh=float(fr["E"].mean()),
               mean_E_new=float(nw["E"].mean()), labels=labels, secondary_counts=sec,
               per_layer={str(l): res[l] for l in LAYERS})
    with open(args.json, "w") as f:
        json.dump(clean(out), f, indent=1, allow_nan=False)
    print(f"\nwritten {args.json}   runtime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
