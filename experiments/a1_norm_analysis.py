"""A1, the norm and the objective — analysis. Applies rules fixed before the measurement.

SPEC AND RULES — fixed 2026-11-12 before any of the new text was run through the model and
before the KL lens was trained. The implementer must not edit this docstring, must write and
test this script on synthetic data before the measurement is run, and must not change it after
seeing real output except to fix a crash (and then must say what changed). The script prints
the sha256 of this docstring and of the docstrings of a1_norm_train.py, a1_norm_measure.py,
a1_fresh_analysis.py and a1_utility.py.

Everything not restated here is as in experiments/a1_utility.py and a1_fresh_analysis.py and is
IMPORTED from them, not re-implemented: the feature transform, the design matrix (intercept;
v, v², v³; all pairwise products), the least-squares risk model (fit, predict), the kept sets
(N − round(q·N) lowest scores, stable sort), selective risk R(q), the gain
G(q) = 1 − R_new(q)/R_base(q), the document bootstrap (multinomial counts over documents,
seed 0, 500 resamples, kept sets held fixed), the five folds by document (make_folds),
load_fresh, features_b and passes_at. q in {0.10, 0.20, 0.30}; q = 0.20 is primary everywhere.

"X against Y passes at level (g, a)" means, as in Rules A and B of a1_fresh_analysis.py:
G(0.20) of X over Y is at least g with its 95% interval above zero, AND R_X(0.20)/R(0) is at
most a with its interval below 1. Levels: strong (0.05, 0.95), weak (0.02, 0.98).
"The interval excludes 5%" means: the upper end of the 95% interval of G(0.20) is below 0.05.

Data
----
results/phaseA/a1_norm_measures.npz    the new positions (experiments/a1_norm_measure.py)
results/phaseA/a1_fresh_measures.npz   the 21,216 positions of the sixth entry; Part R fits on
                                       all of them and never scores them
results/phaseA/token_counts_fit_docs.npy

PART R — the ridge lens: the exploratory finding of the sixth entry, frozen, on new text
-----------------------------------------------------------------------------------------
Layers 8-20. Target s_kl = KL(model ‖ single ridge translator's reading). Feature sets:
  BASE1        s_ent, s_pmax, s_margin, leverage, log1p(count of the current token)
  BASE1+norm   BASE1 + s_est_norm
  FULL1        BASE1 + U_epi, U_epi/U_tot, D_h, D_z
  FULL1+norm   FULL1 + s_est_norm
Fit the four risk models per layer on ALL positions of a1_fresh_measures.npz, with their values
for the feature transform, and apply them unchanged to the new positions. Rejection at fixed
coverage on the new positions. Report per layer R(q)/R(0) for the four models and the oracle,
and G(q) with its interval, over resampled new documents, for three comparisons.

RULE R-i, the norm: BASE1+norm against BASE1.
  "confirmed"          7 or more of the 13 layers pass at the strong level
  "weakly confirmed"   7 or more pass at the weak level
  "not confirmed"      otherwise
RULE R-ii, the ensemble beyond the norm: FULL1+norm against BASE1+norm. First that applies:
  "the ensemble adds beyond the norm"            7 or more of 13 layers pass at the strong level
  "the ensemble adds a little beyond the norm"   7 or more pass at the weak level
  "the ensemble adds nothing material"           the interval excludes 5% at 7 or more layers
  "unresolved"                                   otherwise
RULE R-iii, the registered flag once more: FULL1 against BASE1, labels of Rule B
  ("useful against a single translator" / "weak" / "nothing", 7 of 13).
Expected before the run: R-i confirmed with G between 0.04 and 0.08; R-ii "adds nothing
material" with G between 0.00 and 0.02; R-iii "useful" with G between 0.05 and 0.08.

Secondary for Part R (same definitions, no further labels unless named): q = 0.10 and 0.30 for
the three comparisons; BASE1+norm+D_h against BASE1+norm; for R-ii the number of layers whose
interval excludes 2%; frozen thresholds (for each model the score value that 20% of the
a1_fresh positions exceed in-sample: share of new positions rejected, error left, and the gain
for the three comparisons); and the rankers s_est_norm used raw (lowest norm = riskiest), a
random score (np.random.default_rng(1)) and the oracle.

PART X — both constructions side by side, layers 8, 14 and 19, new positions only
----------------------------------------------------------------------------------
For each lens (ridge; KL = the ensemble of a1_norm_train.py), with that lens's own quantities:
  target   KL(model ‖ that lens's single translator's reading)        (s_kl; kl_s_kl)
  B0       the single translator's entropy, top probability and margin; leverage; log1p(count)
  BN       B0 + the raw norm and the centred norm of the single translator's estimate
           (s_est_norm, s_cnorm; kl_s_est_norm, kl_s_cnorm)
  F0       B0 + U_epi, U_epi/U_tot, D_h, D_z of that lens's ensemble
  FN       BN + the same four
Cross-fitted on the new positions: five folds by document (make_folds). A position of fold f is
scored by a model fitted on the positions that are in another fold AND whose window holds no
position of fold f (the review found that windows shared between folds leak context).
Comparisons per lens and layer: X-i BN against B0; X-ii FN against BN; X-iii F0 against B0.

Validity of the KL lens. A layer is valid if the mean of kl_s_kl over the new positions is
below the mean of s_kl there: a translator trained on KL that does not beat the ridge
translator on KL is not trained. If fewer than 2 of the 3 layers are valid, the KL lens gets
the label "no test" for all three rules and nothing is concluded about the objective. Invalid
layers never count as passing or as excluding.

RULES per lens, over the 3 layers (KL lens: valid layers only):
  X-i    "norms useful": 2 or more layers pass at the strong level; "weak": 2 or more at the
         weak level; "nothing" otherwise
  X-ii   first that applies: "adds beyond the norms" (2 or more pass, strong); "adds a little"
         (2 or more pass, weak); "adds nothing material" (the interval excludes 5% at 2 or more
         layers); "unresolved"
  X-iii  "useful without the norms" / "weak" / "nothing", as X-i
Reading of the KL lens's labels, fixed now:
  X-ii "adds beyond the norms"                     the ensemble has flagging value for a lens
                                                   trained on the tuned-lens objective; the
                                                   withdrawal in the sixth entry holds for the
                                                   ridge construction only
  X-i "norms useful" and X-ii "adds nothing        the same picture in both constructions: the
  material"                                        norm of the estimate is the cheap baseline
                                                   and the ensemble adds nothing material
  X-i "nothing"                                    the norm signal belongs to the ridge
                                                   construction; X-iii and X-ii then say whether
                                                   disagreement flags anything for the trained
                                                   lens
  anything else                                    reported as mixed, with the numbers
Expected before the run, ridge lens: "norms useful", "adds nothing material", "useful without
the norms". No expectation is stated for the KL lens.

Secondary for Part X, per lens and layer: q = 0.10 and 0.30; B0 + raw norm against B0;
B0 + centred norm against B0; BN + D_h against BN; X-i and X-ii with a linear design
(intercept and v only); out-of-fold R² of the four models.
Descriptive, per lens and layer: mean target; mean KL of the ensemble's mean reading; Spearman
of the raw norm with the centred norm, with target_norm, with model_ent and with the target;
Spearman of D_h with ln_spread; and, between the two lenses, Spearman of kl_s_kl with s_kl, of
the two raw norms, of the two D_h and of the two U_epi.

Checks the implementation must assert
-------------------------------------
  1. Part R models are fitted on exactly the positions of a1_fresh_measures.npz and score only
     positions of a1_norm_measures.npz, whose config records first_doc = 1793.
  2. Part X: no position is scored by a model whose training positions include its document or
     any position of a window that holds a position of its fold.
  3. The oracle's R(q) is <= every other ranker's, for every layer, lens and q, in both parts.
  4. The random ranker's R(q)/R(0) is within 0.05 of 1.
  5. In-sample R² of the fuller model >= that of its baseline wherever two nested models are
     fitted.

Output: results/phaseA/a1_norm_analysis.log (stdout) and results/phaseA/a1_norm.json (no NaN
values: write null). The log gives the five docstring hashes, the numbers of positions and
documents, Part R (one row per layer, then the three labels), Part X (one block per lens, one
row per layer, the validity of each KL layer, the labels, the reading), then the secondary and
descriptive tables.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os

import numpy as np
from scipy.stats import spearmanr

import a1_fresh_analysis as F
import a1_utility as U
from a1_fresh_analysis import BASE1, FULL1, LEVELS, clean, features_b, fmt_r, load_fresh, passes_at
from a1_utility import N_FOLDS, QS, R2_TOL, doc_weights, fit, fmt_g, gain, kept_mask, make_folds, \
    predict, ratio, val

LAYERS = list(range(8, 21))
KL_LAYERS = [8, 14, 19]
FIRST_DOC = 1793
Q0 = 0.20
STRONG, WEAK = LEVELS

# ---- Part R feature sets
NORM = ("s_est_norm",)
SETS_R = {"BASE1": BASE1, "BASE1+norm": BASE1 + NORM, "FULL1": FULL1, "FULL1+norm": FULL1 + NORM,
          "BASE1+norm+D_h": BASE1 + NORM + ("D_h",)}
MAIN_R = ("BASE1", "BASE1+norm", "FULL1", "FULL1+norm")
COMP_R = {"R-i": ("BASE1+norm", "BASE1"), "R-ii": ("FULL1+norm", "BASE1+norm"),
          "R-iii": ("FULL1", "BASE1")}
SEC_COMP_R = {"BASE1+norm+D_h vs BASE1+norm": ("BASE1+norm+D_h", "BASE1+norm")}
RANKERS_R = tuple(SETS_R) + ("norm_raw", "random", "oracle")
NESTED_R = (("BASE1", "BASE1+norm"), ("BASE1+norm", "FULL1+norm"), ("BASE1", "FULL1"),
            ("FULL1", "FULL1+norm"), ("BASE1+norm", "BASE1+norm+D_h"),
            ("BASE1+norm+D_h", "FULL1+norm"))
LABELS_RI = ("confirmed", "weakly confirmed", "not confirmed")
LABELS_RII = ("the ensemble adds beyond the norm", "the ensemble adds a little beyond the norm",
              "the ensemble adds nothing material", "unresolved")
LABELS_RIII = ("useful against a single translator", "weak", "nothing")

# ---- Part X feature sets (names of features_b plus the two norms)
DIS = ("U_epi", "U_epi/U_tot", "D_h", "D_z")
B0 = BASE1
BN = B0 + ("s_est_norm", "s_cnorm")
F0 = B0 + DIS
FN = BN + DIS
SETS_X = {"B0": B0, "BN": BN, "F0": F0, "FN": FN, "B0+raw": B0 + ("s_est_norm",),
          "B0+cnorm": B0 + ("s_cnorm",), "BN+D_h": BN + ("D_h",)}
SETS_X_LIN = {"B0 lin": B0, "BN lin": BN, "FN lin": FN}
MAIN_X = ("B0", "BN", "F0", "FN")
COMP_X = {"X-i": ("BN", "B0"), "X-ii": ("FN", "BN"), "X-iii": ("F0", "B0")}
SEC_COMP_X = {"B0+raw vs B0": ("B0+raw", "B0"), "B0+cnorm vs B0": ("B0+cnorm", "B0"),
              "BN+D_h vs BN": ("BN+D_h", "BN"), "X-i linear": ("BN lin", "B0 lin"),
              "X-ii linear": ("FN lin", "BN lin")}
RANKERS_X = tuple(SETS_X) + tuple(SETS_X_LIN) + ("oracle",)
NESTED_X = (("B0", "BN"), ("BN", "FN"), ("B0", "F0"), ("F0", "FN"), ("B0", "B0+raw"),
            ("B0+raw", "BN"), ("B0", "B0+cnorm"), ("B0+cnorm", "BN"), ("BN", "BN+D_h"),
            ("BN+D_h", "FN"), ("B0 lin", "BN lin"), ("BN lin", "FN lin"))
LABELS_XI = ("norms useful", "weak", "nothing")
LABELS_XII = ("adds beyond the norms", "adds a little", "adds nothing material", "unresolved")
LABELS_XIII = ("useful without the norms", "weak", "nothing")
READINGS = {
    "R1": "the ensemble has flagging value for a lens trained on the tuned-lens objective; the "
          "withdrawal in the sixth entry holds for the ridge construction only",
    "R2": "the same picture in both constructions: the norm of the estimate is the cheap baseline "
          "and the ensemble adds nothing material",
    "R3": "the norm signal belongs to the ridge construction; X-iii and X-ii then say whether "
          "disagreement flags anything for the trained lens",
    "mixed": "mixed (see the numbers)"}

# per-layer arrays added to what load_fresh reads
EXTRA_NEW = ("s_est_norm", "s_cnorm", "s_cmean", "est_cnorm", "ln_spread", "est_norm")
KL_KEYS = F.FRESH_LAYER_KEYS[:]  # names without the prefix; leverage is the ridge one


def sha(doc):
    return hashlib.sha256(doc.encode()).hexdigest()[:16]


def docstring_of(path):
    return ast.get_docstring(ast.parse(open(path).read()), clean=False)


# ---------------------------------------------------------------- data

def pad(arr, rows, n_rows=LAYERS[-1] + 1):
    out = np.full((n_rows, arr.shape[-1]), np.nan)
    out[rows] = arr
    return out


def load_new(path, counts):
    """Ridge part through load_fresh; the new ridge quantities; the KL lens in the same layout."""
    a, doc, window = load_fresh(path, counts)
    z = np.load(path)
    for k in EXTRA_NEW:
        a[k] = pad(z[k], LAYERS)
    a["target_norm"] = z["target_norm"].astype(np.float64)
    assert [int(l) for l in z["kl_layers"]] == KL_LAYERS
    kl = {k: pad(z["kl_" + k], KL_LAYERS) for k in KL_KEYS if k != "leverage"}
    for k in EXTRA_NEW:
        kl[k] = pad(z["kl_" + k], KL_LAYERS)
    kl["leverage"] = a["leverage"]                   # a property of the state, not of the lens
    for k in ("log_count", "model_ent", "target_norm"):
        kl[k] = a[k]
    cfg = json.loads(str(z["config"]))
    return a, kl, doc, window, cfg


def feats_x(a, l):
    f = features_b(a, l)
    f.update(s_est_norm=a["s_est_norm"][l], s_cnorm=a["s_cnorm"][l])
    return f


# ---------------------------------------------------------------- labels

def counts_of(items):
    """items: (G, R_new/R(0)) per counted layer. Pass counts at both levels; G upper end < 5%, < 2%."""
    return dict(strong=sum(passes_at(g, rr, *STRONG) for g, rr in items),
                weak=sum(passes_at(g, rr, *WEAK) for g, rr in items),
                excl5=sum(g[2] < 0.05 for g, _ in items),
                excl2=sum(g[2] < 0.02 for g, _ in items))


def label3(items, names, need):
    c = counts_of(items)
    lab = names[0] if c["strong"] >= need else names[1] if c["weak"] >= need else names[2]
    return lab, c


def label4(items, names, need):
    c = counts_of(items)
    if c["strong"] >= need:
        lab = names[0]
    elif c["weak"] >= need:
        lab = names[1]
    elif c["excl5"] >= need:
        lab = names[2]
    else:
        lab = names[3]
    return lab, c


def flags(g, rr):
    return " ".join("pass" if passes_at(g, rr, *lev) else "  - " for lev in LEVELS)


# ---------------------------------------------------------------- selective risk summary

def summarise(y, scores, rankers, comps, boot):
    n = len(y)
    r0 = boot.mean(y, np.ones(n, dtype=bool))
    rq = {q: {nm: boot.mean(y, kept_mask(scores[nm], q)) for nm in rankers} for q in QS}
    res = {"R0": val(*r0)}
    res["R_ratio"] = {str(q): {nm: val(*ratio(rq[q][nm], r0)) for nm in rankers} for q in QS}
    res["R"] = {str(q): {nm: float(rq[q][nm][0]) for nm in rankers} for q in QS}
    res["G"] = {c: {str(q): val(*gain(rq[q][new], rq[q][base])) for q in QS}
                for c, (new, base) in comps.items()}
    return res


# ---------------------------------------------------------------- Part R

def part_r_layer(fr, nw, l, boot, rand_score):
    ff, fn = features_b(fr, l), features_b(nw, l)
    ff["s_est_norm"], fn["s_est_norm"] = fr["s_est_norm"][l], nw["s_est_norm"][l]
    y_fit, y = fr["s_kl"][l], nw["s_kl"][l]
    every = np.ones(len(y_fit), dtype=bool)                  # check 1: all a1_fresh positions
    scores, r2_in, thr = {}, {}, {}
    for name, cols in SETS_R.items():
        beta, r2_in[name] = fit(ff, cols, y_fit, every)
        scores[name] = predict(ff, cols, every, beta, {c: fn[c] for c in cols})
        assert scores[name].shape == y.shape and np.isfinite(scores[name]).all()   # check 1
        s_in = predict(ff, cols, every, beta, {c: ff[c] for c in cols})
        thr[name] = float(s_in[kept_mask(s_in, Q0)].max())   # 20% of a1_fresh scores exceed it
    scores["norm_raw"] = -nw["s_est_norm"][l]                 # lowest norm = riskiest
    scores["random"] = rand_score
    scores["oracle"] = y
    comps = dict(COMP_R, **SEC_COMP_R)
    res = summarise(y, scores, RANKERS_R, comps, boot)
    res["R2_in_fresh"] = r2_in
    n = len(y)
    r0 = boot.mean(y, np.ones(n, dtype=bool))
    fz, rk = {"threshold_fresh": {nm: thr[nm] for nm in MAIN_R}}, {}
    for name in MAIN_R:
        kept = scores[name] <= thr[name]
        rk[name] = boot.mean(y, kept)
        fz[f"rejected_{name}"] = val(*boot.mean((~kept).astype(np.float64), np.ones(n, dtype=bool)))
        fz[f"R_ratio_{name}"] = val(*ratio(rk[name], r0))
    fz["G"] = {c: val(*gain(rk[new], rk[base])) for c, (new, base) in COMP_R.items()}
    res["frozen"] = fz
    return res


# ---------------------------------------------------------------- Part X

def fit_lin(feats, names, y, train):
    """Linear design (intercept and v only), the a1_utility transform."""
    x = np.column_stack([np.ones(int(train.sum()))] +
                        [U.transform(feats[k][train], feats[k][train]) for k in names])
    beta = np.linalg.lstsq(x, y[train], rcond=None)[0]
    return beta, float(U.r2(y[train], x @ beta))


def predict_lin(feats, names, train, beta, test_feats):
    n = len(test_feats[names[0]])
    x = np.column_stack([np.ones(n)] + [U.transform(feats[k][train], test_feats[k]) for k in names])
    return x @ beta


def purged_train(fold, window, k):
    """Positions in another fold whose window holds no position of fold k."""
    bad = np.unique(window[fold == k])
    return (fold != k) & ~np.isin(window, bad)


def crossfit_purged(feats, cols, y, doc, window, fold, linear=False):
    fitter, predictor = (fit_lin, predict_lin) if linear else (fit, predict)
    n = len(y)
    pred = np.full(n, np.nan)
    scored_by = np.full(n, -1)
    r2_in = []
    for k in range(N_FOLDS):
        test = fold == k
        train = purged_train(fold, window, k)
        assert not np.intersect1d(doc[train], doc[test]).size                       # check 2
        assert not np.intersect1d(window[train], window[test]).size                 # check 2
        beta, r = fitter(feats, cols, y, train)
        pred[test] = predictor(feats, cols, train, beta, {c: feats[c][test] for c in cols})
        scored_by[test] = k
        r2_in.append(r)
    assert (scored_by == fold).all() and np.isfinite(pred).all()                     # check 2
    return pred, r2_in


def sp(a, b):
    return float(spearmanr(a, b)[0])


def part_x_layer(a, l, doc, window, fold, boot):
    feats = feats_x(a, l)
    y = a["s_kl"][l]
    scores, r2_in = {}, {}
    for name, cols in SETS_X.items():
        scores[name], r2_in[name] = crossfit_purged(feats, cols, y, doc, window, fold)
    for name, cols in SETS_X_LIN.items():
        scores[name], r2_in[name] = crossfit_purged(feats, cols, y, doc, window, fold, linear=True)
    scores["oracle"] = y
    res = summarise(y, scores, RANKERS_X, dict(COMP_X, **SEC_COMP_X), boot)
    res["R2_in"] = r2_in
    res["R2_oof"] = {nm: val(*boot.r2(y, scores[nm])) for nm in MAIN_X}
    norm = a["s_est_norm"][l]
    res["descriptive"] = dict(
        mean_target=float(y.mean()), mean_ens_kl=float(a["lens_kl"][l].mean()),
        sp_norm_cnorm=sp(norm, a["s_cnorm"][l]), sp_norm_target_norm=sp(norm, a["target_norm"]),
        sp_norm_model_ent=sp(norm, a["model_ent"]), sp_norm_target=sp(norm, y),
        sp_D_h_ln_spread=sp(a["d_h"][l], a["ln_spread"][l]))
    return res


def lens_labels(res, layers):
    """Labels of one lens over the given (valid) layers; need 2."""
    out = {}
    for rule, names in (("X-i", LABELS_XI), ("X-ii", LABELS_XII), ("X-iii", LABELS_XIII)):
        items = [(res[l]["G"][rule]["0.2"], res[l]["R_ratio"]["0.2"][COMP_X[rule][0]]) for l in layers]
        lab, c = (label4 if rule == "X-ii" else label3)(items, names, 2)
        out[rule] = dict(label=lab, counts=c, layers=list(layers),
                         G=[g for g, _ in items], R_ratio_new=[rr for _, rr in items])
    return out


def reading(lab):
    xi, xii = lab["X-i"]["label"], lab["X-ii"]["label"]
    hits = []
    if xii == "adds beyond the norms":
        hits.append("R1")
    if xi == "norms useful" and xii == "adds nothing material":
        hits.append("R2")
    if xi == "nothing":
        hits.append("R3")
    return hits or ["mixed"]


# ---------------------------------------------------------------- checks 3-5

def run_checks(res_r, res_x):
    margins = []
    for l in LAYERS:
        r = res_r[l]
        for q in QS:
            rq = r["R"][str(q)]
            for nm in RANKERS_R:
                assert rq["oracle"] <= rq[nm], ("check 3", "R", l, q, nm, rq["oracle"], rq[nm])
            x = r["R_ratio"][str(q)]["random"][0]
            assert abs(x - 1) <= 0.05, ("check 4", l, q, x)
        for small, big in NESTED_R:
            rs, rb = r["R2_in_fresh"][small], r["R2_in_fresh"][big]
            assert rb >= rs - R2_TOL, ("check 5", "R", l, small, big, rs, rb)
            margins.append(rb - rs)
    for lens, rl in res_x.items():
        for l in KL_LAYERS:
            r = rl[l]
            for q in QS:
                rq = r["R"][str(q)]
                for nm in RANKERS_X:
                    assert rq["oracle"] <= rq[nm], ("check 3", lens, l, q, nm, rq["oracle"], rq[nm])
            for small, big in NESTED_X:
                for k, (rs, rb) in enumerate(zip(r["R2_in"][small], r["R2_in"][big])):
                    assert rb >= rs - R2_TOL, ("check 5", lens, l, k, small, big, rs, rb)
                    margins.append(rb - rs)
    return min(margins)


# ---------------------------------------------------------------- printing

def print_part_r(res_r):
    print("\nPART R — ridge lens; four risk models fitted on all a1_fresh positions, applied unchanged "
          "to the new positions; target s_kl = KL(model ‖ single ridge translator)")
    print("  R(0.20)/R(0): BASE1, BASE1+norm, FULL1, FULL1+norm, oracle | for each of R-i (BASE1+norm vs "
          "BASE1), R-ii (FULL1+norm vs BASE1+norm), R-iii (FULL1 vs BASE1): R_new(0.20)/R(0) [95%], "
          "G(0.20) [95%], pass (0.05, 0.95) (0.02, 0.98)")
    head = f"{'l':>3s} {'B1':>6s} {'B1+n':>6s} {'F1':>6s} {'F1+n':>6s} {'orac':>6s}"
    for c in COMP_R:
        head += f" | {c + ': R_new/R0':>19s} {'G':>22s} {'pass':>9s}"
    print(head)
    for l in LAYERS:
        r = res_r[l]
        rr = r["R_ratio"]["0.2"]
        row = f"{l:3d} " + " ".join(f"{rr[nm][0]:6.3f}" for nm in MAIN_R + ("oracle",))
        for c, (new, _) in COMP_R.items():
            g = r["G"][c]["0.2"]
            row += f" | {fmt_r(rr[new]):>19s} {fmt_g(g):>22s} {flags(g, rr[new]):>9s}"
        print(row)
    labels = {}
    print("\nPart R labels (q = 0.20, 13 layers, 7 needed):")
    for c, names, fn in (("R-i", LABELS_RI, label3), ("R-ii", LABELS_RII, label4),
                         ("R-iii", LABELS_RIII, label3)):
        new = COMP_R[c][0]
        items = [(res_r[l]["G"][c]["0.2"], res_r[l]["R_ratio"]["0.2"][new]) for l in LAYERS]
        lab, cnt = fn(items, names, 7)
        labels[c] = dict(label=lab, counts=cnt, G=[g for g, _ in items], R_ratio_new=[rr for _, rr in items])
        print(f"  RULE {c:6s} {COMP_R[c][0]} vs {COMP_R[c][1]}: \"{lab}\"  (pass strong {cnt['strong']}/13, "
              f"weak {cnt['weak']}/13; interval excludes 5% at {cnt['excl5']}/13, 2% at {cnt['excl2']}/13)"
              f"  G: " + " ".join(f"{g[0]:+.3f}" for g, _ in items))
    return labels


def print_part_x(res_x, valid, kl_means):
    print("\nPART X — both constructions, layers 8, 14, 19, new positions only; cross-fitted, five folds by "
          "document, training positions purged of every window that holds a position of the scored fold")
    labels = {}
    for lens in ("ridge", "KL"):
        rl = res_x[lens]
        print(f"\n  lens: {lens}   target {'s_kl' if lens == 'ridge' else 'kl_s_kl'}")
        print("  R(0.20)/R(0): B0, BN, F0, FN, oracle | for each of X-i (BN vs B0), X-ii (FN vs BN), "
              "X-iii (F0 vs B0): R_new(0.20)/R(0) [95%], G(0.20) [95%], pass (0.05, 0.95) (0.02, 0.98)")
        for l in KL_LAYERS:
            r = rl[l]
            rr = r["R_ratio"]["0.2"]
            row = f"  {l:3d} " + " ".join(f"{rr[nm][0]:6.3f}" for nm in MAIN_X + ("oracle",))
            for c, (new, _) in COMP_X.items():
                g = r["G"][c]["0.2"]
                row += f" | {c}: {fmt_r(rr[new]):>19s} {fmt_g(g):>22s} {flags(g, rr[new]):>9s}"
            print(row)
        if lens == "ridge":
            layers = KL_LAYERS
        else:
            print("  validity of the KL lens (mean kl_s_kl < mean s_kl over the new positions):")
            for l in KL_LAYERS:
                m_kl, m_r = kl_means[l]
                print(f"    layer {l:2d}: mean kl_s_kl {m_kl:.4f}, mean s_kl {m_r:.4f} -> "
                      f"{'valid' if valid[l] else 'NOT valid'}")
            layers = [l for l in KL_LAYERS if valid[l]]
        if lens == "KL" and len(layers) < 2:
            lab = {r: dict(label="no test", layers=layers) for r in COMP_X}
            print(f"  {len(layers)} of 3 layers valid: labels \"no test\" for X-i, X-ii, X-iii; nothing is "
                  f"concluded about the objective")
            labels[lens] = dict(rules=lab, reading=None)
            continue
        lab = lens_labels(rl, layers)
        print(f"  labels over layers {layers} (2 needed):")
        for c in COMP_X:
            cnt = lab[c]["counts"]
            print(f"    RULE {c:6s} {COMP_X[c][0]} vs {COMP_X[c][1]}: \"{lab[c]['label']}\"  (pass strong "
                  f"{cnt['strong']}/{len(layers)}, weak {cnt['weak']}/{len(layers)}; interval excludes 5% at "
                  f"{cnt['excl5']}/{len(layers)})  G: " + " ".join(f"{g[0]:+.3f}" for g in lab[c]["G"]))
        rd = None
        if lens == "KL":
            rd = reading(lab)
            print("  reading (fixed beforehand): " + "; ".join(f"[{h}] {READINGS[h]}" for h in rd))
        labels[lens] = dict(rules=lab, reading=rd)
    return labels


def print_secondary_r(res_r):
    print("\nPart R, secondary: G(q) [95%] at q = 0.10, 0.20, 0.30 and pass at (0.05, 0.95) (0.02, 0.98)"
          " — no labels")
    out = {}
    comps = dict(COMP_R, **SEC_COMP_R)
    for c, (new, base) in comps.items():
        print(f"  {c}: {new} vs {base}")
        items = {q: [] for q in QS}
        for l in LAYERS:
            r = res_r[l]
            row = f"    {l:3d}"
            for q in QS:
                g, rr = r["G"][c][str(q)], r["R_ratio"][str(q)][new]
                items[q].append((g, rr))
                row += f" | q={q}: {fmt_g(g):>22s} {flags(g, rr)}"
            print(row)
        out[c] = {str(q): counts_of(items[q]) for q in QS}
        print("    counts (strong, weak, interval excludes 5%, excludes 2%): " +
              "; ".join(f"q={q}: {out[c][str(q)]['strong']}, {out[c][str(q)]['weak']}, "
                        f"{out[c][str(q)]['excl5']}, {out[c][str(q)]['excl2']}" for q in QS))
    print(f"  R-ii, q = 0.20: layers whose interval excludes 2%: {out['R-ii']['0.2']['excl2']}/13")
    print("\nPart R, secondary: frozen thresholds (score value that 20% of the a1_fresh positions exceed "
          "in-sample)")
    print("  share of new positions rejected B1, B1+n, F1, F1+n | R(kept)/R(all) B1, B1+n, F1, F1+n | "
          "G for R-i, R-ii, R-iii [95%]")
    for l in LAYERS:
        fz = res_r[l]["frozen"]
        print(f"  {l:3d} " + " ".join(f"{fz['rejected_' + m][0]:6.3f}" for m in MAIN_R) + " | " +
              " ".join(f"{fz['R_ratio_' + m][0]:6.3f}" for m in MAIN_R) + " | " +
              " ".join(f"{fmt_g(fz['G'][c]):>22s}" for c in COMP_R))
    print("\nPart R, secondary rankers: R(q)/R(0) at q = 0.10, 0.20, 0.30 for s_est_norm raw (lowest = "
          "riskiest), random, oracle")
    for l in LAYERS:
        rr = res_r[l]["R_ratio"]
        print(f"  {l:3d} " + " | ".join(" ".join(f"{rr[str(q)][nm][0]:6.3f}" for q in QS)
                                        for nm in ("norm_raw", "random", "oracle")))
    return out


def print_secondary_x(res_x, valid):
    out = {}
    print("\nPart X, secondary, per lens and layer (KL layers that are not valid are marked *)")
    for lens in ("ridge", "KL"):
        rl = res_x[lens]
        out[lens] = {}
        print(f"\n  lens {lens}: G(q) [95%] at q = 0.10, 0.20, 0.30, pass at (0.05, 0.95) (0.02, 0.98)")
        for c, (new, base) in dict(COMP_X, **SEC_COMP_X).items():
            print(f"    {c}: {new} vs {base}")
            for l in KL_LAYERS:
                mark = "*" if lens == "KL" and not valid[l] else " "
                row = f"     {l:3d}{mark}"
                for q in QS:
                    g, rr = rl[l]["G"][c][str(q)], rl[l]["R_ratio"][str(q)][new]
                    row += f" | q={q}: {fmt_g(g):>22s} {flags(g, rr)}"
                print(row)
        print("    out-of-fold R^2 [95%]: B0, BN, F0, FN")
        for l in KL_LAYERS:
            r2 = rl[l]["R2_oof"]
            print(f"     {l:3d} " + " ".join(f"{fmt_r(r2[m]):>22s}" for m in MAIN_X))


def print_descriptive(res_x, between):
    print("\nPart X, descriptive: mean target | mean KL of the ensemble's mean reading | Spearman of the raw "
          "norm with the centred norm, target_norm, model_ent, target | Spearman(D_h, ln_spread)")
    for lens in ("ridge", "KL"):
        for l in KL_LAYERS:
            d = res_x[lens][l]["descriptive"]
            print(f"  {lens:5s} {l:3d} {d['mean_target']:9.4f} | {d['mean_ens_kl']:9.4f} | "
                  f"{d['sp_norm_cnorm']:+7.3f} {d['sp_norm_target_norm']:+7.3f} {d['sp_norm_model_ent']:+7.3f} "
                  f"{d['sp_norm_target']:+7.3f} | {d['sp_D_h_ln_spread']:+7.3f}")
    print("  between the lenses: Spearman of kl_s_kl with s_kl | of the two raw norms | of the two D_h | "
          "of the two U_epi")
    for l in KL_LAYERS:
        d = between[l]
        print(f"        {l:3d} {d['s_kl']:+7.3f} | {d['s_est_norm']:+7.3f} | {d['d_h']:+7.3f} | {d['epi']:+7.3f}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="results/phaseA/a1_norm_measures.npz")
    ap.add_argument("--fresh", default="results/phaseA/a1_fresh_measures.npz")
    ap.add_argument("--counts", default="results/phaseA/token_counts_fit_docs.npy")
    ap.add_argument("--json", default="results/phaseA/a1_norm.json")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    hashes = {"a1_norm_analysis": sha(__doc__),
              "a1_norm_train": sha(docstring_of(os.path.join(here, "a1_norm_train.py"))),
              "a1_norm_measure": sha(docstring_of(os.path.join(here, "a1_norm_measure.py"))),
              "a1_fresh_analysis": sha(F.__doc__), "a1_utility": sha(U.__doc__)}
    print("docstring sha256: " + ", ".join(f"{k} {v}" for k, v in hashes.items()))

    counts = np.load(args.counts)
    fr, fr_doc, fr_window = load_fresh(args.fresh, counts)
    fr["s_est_norm"] = pad(np.load(args.fresh)["s_est_norm"], LAYERS)
    nw, kl, doc, window, cfg = load_new(args.new, counts)
    assert cfg["first_doc"] == FIRST_DOC, "check 1: the new file's config does not record first_doc = 1793"

    n, n_docs = len(doc), len(np.unique(doc))
    print(f"Part R fit: {len(fr_doc)} a1_fresh positions from {len(np.unique(fr_doc))} documents "
          f"({len(np.unique(fr_window))} windows)")
    print(f"new positions: {n} from {n_docs} documents ({len(np.unique(window))} windows); config "
          f"first_doc = {cfg['first_doc']}; layers 8-20 (Part R), 8, 14, 19 (Part X); q in {list(QS)}")

    boot = doc_weights(doc)                          # new documents, seed 0, 500 resamples
    fold = make_folds(doc)
    rand_score = np.random.default_rng(1).random(n)
    kept_share = [purged_train(fold, window, k).sum() / (fold != k).sum() for k in range(N_FOLDS)]
    print("Part X purge: share of the other folds' positions kept for training, per fold: " +
          " ".join(f"{x:.3f}" for x in kept_share))

    with np.errstate(divide="ignore", invalid="ignore"):
        res_r = {l: part_r_layer(fr, nw, l, boot, rand_score) for l in LAYERS}
        res_x = {"ridge": {l: part_x_layer(nw, l, doc, window, fold, boot) for l in KL_LAYERS},
                 "KL": {l: part_x_layer(kl, l, doc, window, fold, boot) for l in KL_LAYERS}}
    min_margin = run_checks(res_r, res_x)
    print(f"checks 1-5 passed (smallest in-sample R^2 margin, fuller - nested baseline: {min_margin:.3e})")

    kl_means = {l: (float(kl["s_kl"][l].mean()), float(nw["s_kl"][l].mean())) for l in KL_LAYERS}
    valid = {l: kl_means[l][0] < kl_means[l][1] for l in KL_LAYERS}

    labels = {"R": print_part_r(res_r), "X": print_part_x(res_x, valid, kl_means)}

    print("\n================ secondary ================")
    sec_r = print_secondary_r(res_r)
    print_secondary_x(res_x, valid)
    between = {l: {k: sp(kl[k][l], nw[k][l]) for k in ("s_kl", "s_est_norm", "d_h", "epi")}
               for l in KL_LAYERS}
    print_descriptive(res_x, between)

    out = dict(docstring_sha256=hashes, n_new=n, n_docs_new=n_docs, n_windows_new=len(np.unique(window)),
               n_fresh=len(fr_doc), n_docs_fresh=len(np.unique(fr_doc)), config_new=cfg,
               layers=LAYERS, kl_layers=KL_LAYERS, qs=list(QS), levels=[list(x) for x in LEVELS],
               min_r2_margin=min_margin, purge_kept_share=kept_share, labels=labels,
               kl_validity={str(l): dict(mean_kl_s_kl=kl_means[l][0], mean_s_kl=kl_means[l][1],
                                         valid=valid[l]) for l in KL_LAYERS},
               part_r={str(l): res_r[l] for l in LAYERS}, part_r_secondary_counts=sec_r,
               part_x={lens: {str(l): r[l] for l in KL_LAYERS} for lens, r in res_x.items()},
               between_lenses={str(l): between[l] for l in KL_LAYERS})
    with open(args.json, "w") as f:
        json.dump(clean(out), f, indent=1, allow_nan=False)
    print(f"\nwritten {args.json}")


if __name__ == "__main__":
    main()
