"""A1, usefulness — does lens disagreement reduce lens error on held-out text when used as a flag?

A1 (docs/11-artifacts.md) is a correlation: lens disagreement predicts the lens's reading error
beyond lens entropy and leverage. The review of 2026-11-11 pointed out that a correlation is not
a detector. This script tests the use a flag would have. Setting: early exit. At layer l only
quantities available at layer l may be used to decide whether to trust the lens's reading there;
the model's final output is the truth the reading is scored against and is NOT available to the
flag. No model run: everything is computed from arrays already on disk.

SPEC AND RULE — fixed 2026-11-11 before any of these quantities was computed. The implementer
must not edit this docstring. The script prints the sha256 of this docstring when it starts.

Data
----
results/phaseA/s0_measures.npz   49,152 held-out natural-text positions; arrays main_* are
                                 [24 layers, N]; doc, token, model_ent are [N]
results/phaseA/s0_leverage.npz   leverage [24, N]; window and pos must equal those of s0_measures
results/phaseA/token_counts_fit_docs.npy   count of every token id in the lens's fitting documents
results/phaseA/s1_measures.npz   1,525 fact prompts, bare ("alone"); arrays [2 positions, 24, n]
results/phaseA/s5a_measures.npz  the same facts, "told" and "other"; arrays [2 conds, 2 positions, 24, n]

Features at layer l
-------------------
  BASE   U_ale = main_ale;  p_max = main_pmax;  leverage;  log1p(count of the current token)
  FULL   BASE + U_epi = main_epi;  U_epi/U_tot = main_epi / main_tot;  D_h = main_d_h;  D_z = main_d_z
  BASE+D_h   BASE + D_h only (D_h needs no unembedding, so it is the cheap flag)
The model's own output entropy is not a feature: it is not available at layer l.

Targets at layer l
------------------
  T1  (primary)      KL(model ‖ lens) = main_lens_kl
  T2  (secondary)    top-1 mismatch = 1 − main_top1_match
  T3  (descriptive)  relative state error = main_e_h. The review showed that it moves with the
                     geometry of the final state, so no label is attached to it.

PART 1 — held-out usefulness on natural text
--------------------------------------------
Folds. Five folds by document: docs = np.unique(doc); perm = np.random.default_rng(0)
.permutation(len(docs)); the document docs[perm[i]] goes to fold i % 5. A position is scored only
by a model fitted on the other four folds.

Risk model, one per layer, target, feature set and fold. Each feature x is replaced by
v = (number of training values <= x) / n_train − 0.5, with the training fold's values used for
both training and test positions. Design matrix: intercept; v, v², v³ for every feature; v_i·v_j
for every pair i < j. Ordinary least squares of the target on the design (np.linalg.lstsq). The
out-of-fold prediction is the position's risk score.

Rankers compared: BASE, FULL, BASE+D_h; the single features U_ale, leverage, U_epi and D_h used
raw (higher = riskier); a random score (np.random.default_rng(1)); and the oracle (the target).

Selective risk. For a rejection rate q in {0.10, 0.20, 0.30}: keep the N − round(q·N) positions
with the lowest scores (ties broken by position index, stable sort). R(q) = mean of the target
over the kept positions; R(0) = mean over all.

Reported per layer and target, for every ranker: R(q) / R(0). And for FULL against BASE:
  gain G(q) = 1 − R_FULL(q) / R_BASE(q)          the share of BASE's remaining error that FULL removes
  gap closed = (R_BASE − R_FULL) / (R_BASE − R_oracle)
  out-of-fold R² of BASE and of FULL
Intervals: 95% percentile over 500 resamples of documents (multinomial counts, seed 0), with the
kept sets held fixed and the means recomputed with the resampled weights.

RULE (primary): target T1, q = 0.20, layers 8–20.
  "useful"   G(0.20) >= 0.05 with the interval above zero at 7 or more of the 13 layers
  "weak"     the same at G(0.20) >= 0.02
  "nothing"  otherwise
The thresholds are a judgment fixed in advance: FULL must leave at least 5% less error than BASE
among the kept positions. Secondary, same labels: q = 0.10 and 0.30; target T2; BASE+D_h against
BASE.

PART 2 — transfer to the fact prompts, unchanged
------------------------------------------------
Fit on all N natural-text positions, per layer and target, with the Part 1 risk model but without
the token-count feature (the fact-prompt archives do not store the token read):
  BASE' = U_ale, p_max, leverage        FULL' = BASE' + U_epi, U_epi/U_tot, D_h, D_z
Apply the fitted model, with the natural-text feature transform, to six prompt sets:
{alone, told, other} × {subject position, final position}, all 1,525 facts each. In those
archives the arrays are ale, pmax, leverage, epi, tot, d_h, d_z, lens_kl, top1_match, e_h.

Reported per set, layer and target, for BASE' and FULL':
  Spearman of the score with the target (plain, over the 1,525 facts)
  R(0.20) / R(0), and the gain G(0.20) of FULL' over BASE'
  mean predicted target and mean actual target (shift in level)
Intervals: 95% percentile over 1000 resamples of facts drawn inside each relation (relations from
results/phaseA/s1_facts.json, as in s1_analysis.py), kept sets held fixed.

RULE per prompt set: target T1, q = 0.20, layers 8–20.
  "transfers"        G(0.20) >= 0.05 with the interval above zero at 7 or more of 13 layers
  "weakly"           the same at 0.02
  "hurts"            G(0.20) <= −0.05 with the interval below zero at 7 or more of 13 layers
  "does not"         otherwise
Expected before the run, from s5a_explore.py block E5: told at the final position does not
transfer, because inside those prompts disagreement did not track KL at layers 14–17.

Checks the implementation must assert
-------------------------------------
  1. window and pos of s0_leverage.npz equal those of s0_measures.npz.
  2. No position is scored by a model whose training folds contain its document.
  3. The oracle's R(q) is <= every other ranker's, for every layer, target and q.
  4. The random ranker's R(q)/R(0) is within 0.05 of 1 for T1 at layers 8–20.
  5. In-sample R² of FULL >= in-sample R² of BASE on every training fold (the models are nested).

Output: results/phaseA/a1_utility.log (stdout) and results/phaseA/a1_utility.json. The log starts
with the docstring hash, then for Part 1 a table per target with one row per layer 8–20 (R(q)/R(0)
at q = 0.20 for every ranker, G with its interval at the three q, gap closed, the two R²), then
the labels; for Part 2 one block per prompt set with one row per layer 8–20, then the labels.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from purged_window_folds import analysis_splits, fold_diagnostics, write_diagnostics
import json

import numpy as np
from scipy.stats import rankdata

RESULTS = "results/phaseA"
REVISION_RESULTS = "revision_results/splits"
LAYERS_RULE = list(range(8, 21))
QS = (0.10, 0.20, 0.30)
N_FOLDS = 5
N_BOOT_DOCS = 500
N_BOOT_FACTS = 1000
R2_TOL = 1e-12          # floating-point slack for check 5 (nested least squares)

TARGETS = ("T1", "T2", "T3")
BASE = ("U_ale", "p_max", "leverage", "log_count")
FULL = BASE + ("U_epi", "U_epi/U_tot", "D_h", "D_z")
BASE_DH = BASE + ("D_h",)
SETS = {"BASE": BASE, "FULL": FULL, "BASE+D_h": BASE_DH}
SINGLES = ("U_ale", "leverage", "U_epi", "D_h")
RANKERS = tuple(SETS) + SINGLES + ("random", "oracle")
BASE_P = ("U_ale", "p_max", "leverage")                       # Part 2: no token count
FULL_P = BASE_P + ("U_epi", "U_epi/U_tot", "D_h", "D_z")
SETS_P = {"BASE'": BASE_P, "FULL'": FULL_P}
PROMPT_SETS = [(c, p) for c in ("alone", "told", "other") for p in ("subject", "final")]


# ---------------------------------------------------------------- features and targets

def layer_features(a, l):
    """Features at layer l from arrays named as in s0_measures (prefix main_ stripped)."""
    f = {"U_ale": a["ale"][l], "p_max": a["pmax"][l], "leverage": a["leverage"][l],
         "U_epi": a["epi"][l], "U_epi/U_tot": a["epi"][l] / a["tot"][l],
         "D_h": a["d_h"][l], "D_z": a["d_z"][l]}
    if "log_count" in a:
        f["log_count"] = a["log_count"]
    return f


def layer_targets(a, l):
    return {"T1": a["lens_kl"][l], "T2": 1.0 - a["top1_match"][l], "T3": a["e_h"][l]}


# ---------------------------------------------------------------- risk model

def transform(train, x):
    """v = (number of training values <= x) / n_train - 0.5."""
    s = np.sort(train)
    return np.searchsorted(s, x, side="right") / len(s) - 0.5


def design(vs):
    """Intercept; v, v^2, v^3 for every feature; v_i * v_j for every pair i < j."""
    cols = [np.ones(len(vs[0]))]
    for v in vs:
        cols += [v, v ** 2, v ** 3]
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            cols.append(vs[i] * vs[j])
    return np.column_stack(cols)


def r2(y, pred):
    return 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def fit(feats, names, y, train):
    """Least squares of y on the design, on the positions `train`. Returns (beta, in-sample R^2).

    The transform of every feature uses the training values only.
    """
    xtr = design([transform(feats[k][train], feats[k][train]) for k in names])
    beta = np.linalg.lstsq(xtr, y[train], rcond=None)[0]
    return beta, float(r2(y[train], xtr @ beta))


def predict(feats, names, train, beta, test_feats):
    """Risk score of the test features, transformed with the training values of `feats`."""
    xte = design([transform(feats[k][train], test_feats[k]) for k in names])
    return xte @ beta


# ---------------------------------------------------------------- selective risk

def kept_mask(score, q):
    """Keep the N - round(q N) positions with the lowest scores (stable sort: ties by index)."""
    n = len(score)
    keep = n - int(round(q * n))
    mask = np.zeros(n, dtype=bool)
    mask[np.argsort(score, kind="stable")[:keep]] = True
    return mask


class Boot:
    """Weighted sums under resampling: point value and one value per resample.

    unit: index of the resampling unit (document) of every element, or None when the
    elements themselves are the units (facts). weights: [B, n_units].
    """

    def __init__(self, weights, unit=None):
        self.w = weights
        self.unit = unit

    def sums(self, x):
        if self.unit is None:
            return np.float64(x.sum()), self.w @ x   # np.float64: 0/0 gives nan, not an exception
        per = np.bincount(self.unit, weights=x, minlength=self.w.shape[1])
        return np.float64(per.sum()), self.w @ per

    def mean(self, y, mask):
        m = mask.astype(np.float64)
        sy, by = self.sums(y * m)
        sm, bm = self.sums(m)
        return sy / sm, by / bm

    def pearson(self, a, b):
        s = [self.sums(c) for c in (np.ones_like(a), a, b, a * a, b * b, a * b)]

        def r(n, sa, sb, saa, sbb, sab):
            return (sab - sa * sb / n) / np.sqrt((saa - sa * sa / n) * (sbb - sb * sb / n))

        return r(*[p for p, _ in s]), r(*[bb for _, bb in s])

    def r2(self, y, pred):
        s1, b1 = self.sums(np.ones_like(y))
        sy, by = self.sums(y)
        syy, byy = self.sums(y * y)
        se, be = self.sums((y - pred) ** 2)
        return 1 - se / (syy - sy * sy / s1), 1 - be / (byy - by * by / b1)


def doc_weights(doc, n_boot=N_BOOT_DOCS, seed=0):
    """Multinomial counts over documents, as DocBootstrap in s0_analysis.py."""
    _, inv = np.unique(doc, return_inverse=True)
    n_docs = int(inv.max()) + 1
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_docs, np.full(n_docs, 1 / n_docs), size=n_boot).astype(np.float64)
    return Boot(counts, inv)


def fact_weights(rel, n_boot=N_BOOT_FACTS, seed=0):
    """Multinomial counts over facts inside each relation, as FactBootstrap in s1_analysis.py."""
    rng = np.random.default_rng(seed)
    w = np.zeros((n_boot, len(rel)))
    for r in np.unique(rel):
        j = np.flatnonzero(rel == r)
        w[:, j] = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), size=n_boot)
    return Boot(w)


def val(point, boot):
    """[point, lo, hi] with the 95% percentile interval."""
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [float(point), float(lo), float(hi)]


def ratio(a, b):
    return a[0] / b[0], a[1] / b[1]


def gain(r_new, r_base):
    """G = 1 - R_new / R_base, point and resamples."""
    return 1 - r_new[0] / r_base[0], 1 - r_new[1] / r_base[1]


# ---------------------------------------------------------------- folds

def make_folds(doc):
    """Fold of every position: docs[perm[i]] goes to fold i % 5."""
    docs = np.unique(doc)
    perm = np.random.default_rng(0).permutation(len(docs))
    fold_of_doc = np.empty(len(docs), dtype=np.int64)
    fold_of_doc[perm] = np.arange(len(docs)) % N_FOLDS
    return fold_of_doc[np.searchsorted(docs, doc)]


# ---------------------------------------------------------------- Part 1

def part1_layer(a, l, doc, fold, rand_score, boot, window=None):
    window = a.get("_window") if window is None else window
    feats = layer_features(a, l)
    targets = layer_targets(a, l)
    n = len(doc)
    out, r2_in = {}, {}
    for t, y in targets.items():
        scores, r2_in[t] = {}, {}
        for name, cols in SETS.items():
            pred = np.full(n, np.nan)
            scored_by = np.full(n, -1)
            r2_in[t][name] = []
            for train, test, diagnostic in analysis_splits(doc, fold, window):
                k = diagnostic["fold"]
                # check 2: no document of the test fold is among the training documents
                assert not np.intersect1d(doc[train], doc[test]).size
                beta, r = fit(feats, cols, y, train)
                pred[test] = predict(feats, cols, train, beta, {c: feats[c][test] for c in cols})
                scored_by[test] = k
                r2_in[t][name].append(r)
            assert (scored_by == fold).all() and np.isfinite(pred).all()    # check 2
            scores[name] = pred
        for name in SINGLES:
            scores[name] = feats[name]
        scores["random"] = rand_score
        scores["oracle"] = y

        everything = np.ones(n, dtype=bool)
        r0 = boot.mean(y, everything)
        rq = {q: {name: boot.mean(y, kept_mask(s, q)) for name, s in scores.items()} for q in QS}
        res = {"R0": val(*r0)}
        res["R_ratio"] = {str(q): {name: val(*ratio(rq[q][name], r0)) for name in RANKERS} for q in QS}
        res["R"] = {str(q): {name: float(rq[q][name][0]) for name in RANKERS} for q in QS}
        res["G_FULL"] = {str(q): val(*gain(rq[q]["FULL"], rq[q]["BASE"])) for q in QS}
        res["G_BASE+D_h"] = {str(q): val(*gain(rq[q]["BASE+D_h"], rq[q]["BASE"])) for q in QS}
        gap = {}
        for q in QS:
            b, f, o = rq[q]["BASE"], rq[q]["FULL"], rq[q]["oracle"]
            gap[str(q)] = val((b[0] - f[0]) / (b[0] - o[0]), (b[1] - f[1]) / (b[1] - o[1]))
        res["gap_closed"] = gap
        res["R2_oof"] = {name: val(*boot.r2(y, scores[name])) for name in SETS}
        res["R2_in"] = r2_in[t]
        out[t] = res
    return out


def check_part1(res, layers):
    """Checks 3, 4 and 5 on the Part 1 results."""
    for l in layers:
        for t in TARGETS:
            r = res[l][t]
            for q in QS:
                rq = r["R"][str(q)]
                for name in RANKERS:
                    assert rq["oracle"] <= rq[name], ("check 3", l, t, q, name, rq["oracle"], rq[name])
                if t == "T1" and l in LAYERS_RULE:
                    x = r["R_ratio"][str(q)]["random"][0]
                    assert abs(x - 1) <= 0.05, ("check 4", l, q, x)
            for k, (rb, rf) in enumerate(zip(r["R2_in"]["BASE"], r["R2_in"]["FULL"])):
                assert rf >= rb - R2_TOL, ("check 5", l, t, k, rb, rf)
    return min(rf - rb for l in layers for t in TARGETS
               for rb, rf in zip(res[l][t]["R2_in"]["BASE"], res[l][t]["R2_in"]["FULL"]))


def label(gs, thresholds, names, hurt=None):
    """gs: [point, lo, hi] per rule layer. thresholds in decreasing order, then the fall-back name."""
    for th, name in zip(thresholds, names):
        if sum(g[0] >= th and g[1] > 0 for g in gs) >= 7:
            return name
    if hurt is not None and sum(g[0] <= -hurt[0] and g[2] < 0 for g in gs) >= 7:
        return hurt[1]
    return names[-1]


def label_part1(gs):
    return label(gs, (0.05, 0.02), ("useful", "weak", "nothing"))


def label_part2(gs):
    return label(gs, (0.05, 0.02), ("transfers", "weakly", "does not"), hurt=(0.05, "hurts"))


def passes(gs, th):
    return sum(g[0] >= th and g[1] > 0 for g in gs)


def fmt_g(g):
    return f"{g[0]:+.3f}[{g[1]:+.3f},{g[2]:+.3f}]"


def print_part1(res):
    short = {"BASE": "BASE", "FULL": "FULL", "BASE+D_h": "B+Dh", "U_ale": "Uale",
             "leverage": "lev", "U_epi": "Uepi", "D_h": "D_h", "random": "rand", "oracle": "orac"}
    for t in TARGETS:
        print(f"\nPart 1, target {t}: R(0.20)/R(0) per ranker | G = 1 - R_FULL/R_BASE [95%] at q = "
              f"0.10, 0.20, 0.30 | gap closed at q = 0.10, 0.20, 0.30 | out-of-fold R^2 BASE, FULL")
        head = f"{'l':>3s} " + " ".join(f"{short[n]:>6s}" for n in RANKERS)
        head += " | " + " ".join(f"{'G(' + str(q) + ')':>22s}" for q in QS)
        head += " | " + " ".join(f"{'gap' + str(q):>8s}" for q in QS) + f" | {'R2 B':>7s} {'R2 F':>7s}"
        print(head)
        for l in LAYERS_RULE:
            r = res[l][t]
            row = f"{l:3d} " + " ".join(f"{r['R_ratio']['0.2'][n][0]:6.3f}" for n in RANKERS)
            row += " | " + " ".join(f"{fmt_g(r['G_FULL'][str(q)]):>22s}" for q in QS)
            row += " | " + " ".join(f"{r['gap_closed'][str(q)][0]:+8.3f}" for q in QS)
            row += f" | {r['R2_oof']['BASE'][0]:7.4f} {r['R2_oof']['FULL'][0]:7.4f}"
            print(row)


def part1_labels(res):
    rules = [("primary: T1, q = 0.20, FULL vs BASE", "T1", "0.2", "G_FULL"),
             ("secondary: T1, q = 0.10, FULL vs BASE", "T1", "0.1", "G_FULL"),
             ("secondary: T1, q = 0.30, FULL vs BASE", "T1", "0.3", "G_FULL"),
             ("secondary: T2, q = 0.20, FULL vs BASE", "T2", "0.2", "G_FULL"),
             ("secondary: T1, q = 0.20, BASE+D_h vs BASE", "T1", "0.2", "G_BASE+D_h")]
    labels = {}
    print("\nPart 1 labels (layers 8-20; layers with G >= 0.05 and >= 0.02, interval above zero):")
    for desc, t, q, key in rules:
        gs = [res[l][t][key][q] for l in LAYERS_RULE]
        lab = label_part1(gs)
        labels[desc] = dict(label=lab, n_005=passes(gs, 0.05), n_002=passes(gs, 0.02),
                            G=[g[0] for g in gs])
        print(f"  {desc:44s} {lab:8s} ({passes(gs, 0.05):2d}/13 at 0.05, {passes(gs, 0.02):2d}/13 at 0.02)"
              f"  G: " + " ".join(f"{g[0]:+.3f}" for g in gs))
    return labels


# ---------------------------------------------------------------- Part 2

def part2_layer(a, l, prompt_arrays, boot_f):
    """Fit on all natural-text positions at layer l; apply to every prompt set."""
    feats = layer_features(a, l)
    targets = layer_targets(a, l)
    every = np.ones(len(feats["U_ale"]), dtype=bool)
    out = {}
    pf = {s: layer_features(pa, l) for s, pa in prompt_arrays.items()}
    pt = {s: layer_targets(pa, l) for s, pa in prompt_arrays.items()}
    preds = {t: {} for t in TARGETS}
    for t, y in targets.items():
        for name, cols in SETS_P.items():
            beta, _ = fit(feats, cols, y, every)
            for s in prompt_arrays:
                preds[t][(s, name)] = predict(feats, cols, every, beta, pf[s])
    for s in prompt_arrays:
        out[s] = {}
        for t in TARGETS:
            y = pt[s][t]
            n = len(y)
            all_facts = np.ones(n, dtype=bool)
            r0 = boot_f.mean(y, all_facts)
            res = {"R0": val(*r0), "mean_actual": val(*r0)}
            rq = {}
            for name in SETS_P:
                p = preds[t][(s, name)]
                rq[name] = boot_f.mean(y, kept_mask(p, 0.20))
                res[name] = {"spearman": val(*boot_f.pearson(rankdata(p), rankdata(y))),
                             "R_ratio_0.2": val(*ratio(rq[name], r0)),
                             "mean_pred": val(*boot_f.mean(p, all_facts))}
            res["G_0.2"] = val(*gain(rq["FULL'"], rq["BASE'"]))
            out[s][t] = res
    return out


def print_part2(res2):
    labels = {}
    for s in res2[LAYERS_RULE[0]]:
        print(f"\nPart 2, prompt set {s}")
        for t in TARGETS:
            print(f"  target {t}: Spearman BASE', FULL' | R(0.20)/R(0) BASE', FULL' | G(0.20) [95%] | "
                  f"mean predicted BASE', FULL' | mean actual")
            for l in LAYERS_RULE:
                r = res2[l][s][t]
                b, f = r["BASE'"], r["FULL'"]
                print(f"  {l:3d} {b['spearman'][0]:+6.3f} {f['spearman'][0]:+6.3f} | "
                      f"{b['R_ratio_0.2'][0]:6.3f} {f['R_ratio_0.2'][0]:6.3f} | {fmt_g(r['G_0.2']):>22s} | "
                      f"{b['mean_pred'][0]:9.4f} {f['mean_pred'][0]:9.4f} | {r['mean_actual'][0]:9.4f}")
    print("\nPart 2 labels (T1, q = 0.20, FULL' vs BASE', layers 8-20):")
    for s in res2[LAYERS_RULE[0]]:
        gs = [res2[l][s]["T1"]["G_0.2"] for l in LAYERS_RULE]
        lab = label_part2(gs)
        n_hurt = sum(g[0] <= -0.05 and g[2] < 0 for g in gs)
        labels[s] = dict(label=lab, n_005=passes(gs, 0.05), n_002=passes(gs, 0.02), n_hurt=n_hurt,
                         G=[g[0] for g in gs])
        print(f"  {s:16s} {lab:10s} ({passes(gs, 0.05):2d}/13 at 0.05, {passes(gs, 0.02):2d}/13 at 0.02, "
              f"{n_hurt:2d}/13 at -0.05)  G: " + " ".join(f"{g[0]:+.3f}" for g in gs))
    return labels


# ---------------------------------------------------------------- data

NAMES = ("ale", "pmax", "epi", "tot", "d_h", "d_z", "lens_kl", "top1_match", "e_h")


def load_natural():
    z = np.load(f"{RESULTS}/s0_measures.npz")
    zl = np.load(f"{RESULTS}/s0_leverage.npz")
    # check 1
    assert np.array_equal(z["window"], zl["window"]) and np.array_equal(z["pos"], zl["pos"])
    a = {k: z[f"main_{k}"] for k in NAMES}
    a["_window"] = z["window"].copy()
    a["leverage"] = zl["leverage"]
    a["log_count"] = np.log1p(np.load(f"{RESULTS}/token_counts_fit_docs.npy")[z["token"]].astype(np.float64))
    return a, z["doc"], [int(l) for l in z["layers"]]


def load_prompts():
    s1 = np.load(f"{RESULTS}/s1_measures.npz")
    s5 = np.load(f"{RESULTS}/s5a_measures.npz")
    assert np.array_equal(s1["ids"], s5["ids"])
    assert list(s1["positions"]) == ["subject", "final"] and list(s5["positions"]) == ["subject", "final"]
    assert list(s5["conds"]) == ["told", "other"]
    keys = NAMES + ("leverage",)
    sets = {}
    for pi, p in enumerate(("subject", "final")):
        sets[f"alone/{p}"] = {k: s1[k][pi] for k in keys}
        for ci, c in enumerate(("told", "other")):
            sets[f"{c}/{p}"] = {k: s5[k][ci, pi] for k in keys}
    sets = {f"{c}/{p}": sets[f"{c}/{p}"] for c, p in PROMPT_SETS}
    spec = json.load(open(f"{RESULTS}/s1_facts.json"))
    by_id = {f["id"]: f for f in spec["facts"]}
    facts = [by_id[int(i)] for i in s1["ids"]]
    props = list(spec["templates"])
    rel = np.array([props.index(f["prop"]) for f in facts])
    return sets, rel


# ---------------------------------------------------------------- main

def run(a, doc, layers, prompt_sets, rel):
    fold = make_folds(doc)
    rand_score = np.random.default_rng(1).random(len(doc))
    boot = doc_weights(doc)
    with np.errstate(divide="ignore", invalid="ignore"):
        res1 = {l: part1_layer(a, l, doc, fold, rand_score, boot) for l in layers}
    min_margin = check_part1(res1, layers)
    print(f"checks 1-5 passed (smallest in-sample R^2 margin FULL - BASE: {min_margin:.3e})")
    print_part1(res1)
    labels1 = part1_labels(res1)
    boot_f = fact_weights(rel)
    with np.errstate(divide="ignore", invalid="ignore"):
        res2 = {l: part2_layer(a, l, prompt_sets, boot_f) for l in layers}
    labels2 = print_part2(res2)
    return res1, labels1, res2, labels2


def main():
    print(f"docstring sha256 {hashlib.sha256(__doc__.encode()).hexdigest()[:16]}")
    a, doc, layers = load_natural()
    prompt_sets, rel = load_prompts()
    n_docs = len(np.unique(doc))
    print(f"{len(doc)} natural-text positions from {n_docs} documents; {len(rel)} facts in "
          f"{len(np.unique(rel))} relations; layers {layers[0]}-{layers[-1]} computed, 8-20 shown")
    res1, labels1, res2, labels2 = run(a, doc, layers, prompt_sets, rel)
    diagnostics = fold_diagnostics(doc, a["_window"], make_folds(doc))
    write_diagnostics(f"{REVISION_RESULTS}/a1_utility.folds.json", diagnostics)
    out = dict(fold_diagnostics=diagnostics, docstring_sha256=hashlib.sha256(__doc__.encode()).hexdigest()[:16],
               n=len(doc), n_docs=n_docs, n_facts=len(rel), layers=layers, qs=list(QS),
               boot_docs=N_BOOT_DOCS, boot_facts=N_BOOT_FACTS, rankers=list(RANKERS),
               part1={str(l): res1[l] for l in layers}, part1_labels=labels1,
               part2={str(l): res2[l] for l in layers}, part2_labels=labels2)
    Path(REVISION_RESULTS).mkdir(parents=True, exist_ok=True)
    with open(f"{REVISION_RESULTS}/a1_utility.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
