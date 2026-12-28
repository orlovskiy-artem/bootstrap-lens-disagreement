"""A1 on fresh text — EXPLORATORY, written in the main session on 2026-11-11 AFTER the output of
a1_fresh_analysis.py had been seen. Nothing here was registered and nothing here feeds a rule.
No model run: arrays on disk only.

  E1  What the registered gain is made of. KL = cross-entropy − the model's output entropy H.
      For the frozen Part A flags (fitted on S0, applied to fresh text, 20% rejection): mean KL,
      cross-entropy and H among the kept positions for BASE and for FULL, and the share of the KL
      difference that comes from lower cross-entropy and from higher H in the kept set.
  E2  Fresh positions, partial rank correlation of each disagreement measure with KL, with
      cross-entropy and with H, the BASE features held fixed (same design as the flag, on ranks).
  E3  Part B with more single-translator information in the baseline, five folds by fresh
      document, target s_kl, 20% rejection, gain of adding the four disagreement measures:
        a  as registered (BASE1)
        b  BASE1 + the norm of the single translator's estimate (s_est_norm)
        c  BASE1 + the model's output entropy H (anyone who runs the whole model has it)
        d  BASE1 + s_est_norm + H
  E5  The norm of the estimate, after E3b was seen. Same folds and target as E3, 20% rejection:
        e  BASE1 + s_est_norm against BASE1 (what the norm adds by itself)
        f  BASE1 + s_est_norm + D_h against BASE1 + s_est_norm
        g  BASE1 + s_est_norm + raw_spread against BASE1 + s_est_norm
        h  FULL1 + s_est_norm against FULL1 (what the norm adds once disagreement is in)
        i  the registered ensemble flag cross-fitted on fresh text with the ensemble's own
           est_norm in both: FULL + est_norm against BASE + est_norm, target KL(model ‖ ensemble)
      and rank correlations of s_est_norm with s_kl, D_h, raw_spread, H, ||h_L|| and with the
      ensemble's est_norm; and of each disagreement measure with s_est_norm, BASE1 held fixed.
  E6  A1 itself on fresh text: partial rank correlation of each disagreement measure (and of
      raw_spread) with s_kl, with BASE1 held fixed, and with BASE1 and s_est_norm held fixed.
  E7  The two parts of D_h = raw_spread / est_norm (checked to be exact). Target s_kl, 20%
      rejection, same folds: BASE1 + raw_spread, BASE1 + D_h, BASE1 + s_est_norm, and
      BASE1 + s_est_norm + raw_spread, each against BASE1.
  E8  Fact prompts of S5b (454 facts, results/phaseA/s5b_measures.npz): partial rank correlation
      of D_h, U_epi and raw_spread with KL(model ‖ ensemble), with U_ale, p_max and leverage held
      fixed, and with est_norm held fixed as well. Median over layers 8-20 and the number of
      layers where it is positive. Cubic terms of the ranks, no products (454 facts).
  E4  How much the rejected sets of BASE and FULL overlap (Part A, 20%), and how much the
      rejected sets of FULL (Part A, frozen) and FULL1 (Part B, cross-fitted) overlap.

Output: results/phaseA/a1_fresh_explore.log (stdout), results/phaseA/a1_fresh_explore.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from purged_window_folds import fold_diagnostics, write_diagnostics

import numpy as np
from scipy.stats import rankdata

import a1_utility as U
from a1_utility import SETS, design, doc_weights, fit, gain, kept_mask, layer_features, load_natural, make_folds, predict, ratio, val
from a1_fresh_analysis import BASE1, FULL1, LAYERS, crossfit, features_b, load_fresh

Q = 0.20
DIS = ("U_epi", "U_epi/U_tot", "D_h", "D_z")


def jaccard(a, b):
    return float((a & b).sum() / (a | b).sum())


def resid(x, X):
    return x - X @ np.linalg.lstsq(X, x, rcond=None)[0]


def main():
    s0, s0_doc, _ = load_natural()
    counts = np.load(f"{U.RESULTS}/token_counts_fit_docs.npy")
    fr, doc, window = load_fresh(f"{U.RESULTS}/a1_fresh_measures.npz", counts)
    assert not np.intersect1d(window, s0["_window"]).size, "S0 and fresh contextual windows overlap"
    assert not np.intersect1d(doc, s0_doc).size, "S0 and fresh documents overlap"
    z = np.load(f"{U.RESULTS}/a1_fresh_measures.npz")
    s_est_norm = z["s_est_norm"]
    H = fr["model_ent"]
    n = len(doc)
    boot, fold = doc_weights(doc), make_folds(doc)
    every0 = np.ones(len(s0_doc), dtype=bool)
    out = {"E1": {}, "E2": {}, "E3": {}, "E4": {}}
    rej_full_a = {}

    print("EXPLORATORY — not registered. Fresh positions:", n)
    print("\nE1  frozen Part A flags at 20% rejection: means among the kept positions")
    print("  l | KL  BASE  FULL | CE  BASE  FULL | H  BASE  FULL | all: KL  CE  H | "
          "share of the KL difference from CE, from H | CE change of FULL vs BASE [95%]")
    for l in LAYERS:
        fs, ff = layer_features(s0, l), layer_features(fr, l)
        y0, y = s0["lens_kl"][l], fr["lens_kl"][l]
        ce = y + H
        kept = {}
        for name in ("BASE", "FULL"):
            cols = SETS[name]
            beta, _ = fit(fs, cols, y0, every0)
            kept[name] = kept_mask(predict(fs, cols, every0, beta, {c: ff[c] for c in cols}), Q)
        kb, kf = kept["BASE"], kept["FULL"]
        rej_full_a[l] = ~kf
        dkl = y[kb].mean() - y[kf].mean()
        dce = ce[kb].mean() - ce[kf].mean()
        dh = H[kf].mean() - H[kb].mean()
        g_ce = val(*gain(boot.mean(ce, kf), boot.mean(ce, kb)))
        out["E1"][l] = dict(KL=[float(y[kb].mean()), float(y[kf].mean())],
                            CE=[float(ce[kb].mean()), float(ce[kf].mean())],
                            H=[float(H[kb].mean()), float(H[kf].mean())],
                            all=[float(y.mean()), float(ce.mean()), float(H.mean())],
                            share_CE=float(dce / dkl), share_H=float(dh / dkl), G_CE=g_ce)
        out["E4"][l] = dict(jaccard_rejected_BASE_FULL=jaccard(~kb, ~kf))
        print(f"  {l:2d} | {y[kb].mean():.3f} {y[kf].mean():.3f} | {ce[kb].mean():.3f} {ce[kf].mean():.3f} | "
              f"{H[kb].mean():.3f} {H[kf].mean():.3f} | {y.mean():.3f} {ce.mean():.3f} {H.mean():.3f} | "
              f"{dce / dkl:+.2f} {dh / dkl:+.2f} | {g_ce[0]:+.3f}[{g_ce[1]:+.3f},{g_ce[2]:+.3f}]")

    print("\nE2  fresh positions, partial rank correlation with the BASE features held fixed: "
          "with KL / with cross-entropy / with the model's output entropy H")
    print("  l | " + " | ".join(f"{m:>20s}" for m in DIS))
    for l in LAYERS:
        ff = layer_features(fr, l)
        X = design([rankdata(ff[c]) / n - 0.5 for c in U.BASE])
        y = fr["lens_kl"][l]
        tg = [resid(rankdata(v), X) for v in (y, y + H, H)]
        row = {}
        for m in DIS:
            r = resid(rankdata(ff[m]), X)
            row[m] = [float(np.corrcoef(r, t)[0, 1]) for t in tg]
        out["E2"][l] = row
        print(f"  {l:2d} | " + " | ".join("  ".join(f"{v:+.2f}" for v in row[m]) for m in DIS))

    print("\nE3  Part B, target s_kl, 20% rejection, five folds by fresh document: gain of adding the "
          "four disagreement measures to a baseline with more single-translator information")
    variants = {"a as registered": (), "b + s_est_norm": ("s_est_norm",), "c + H": ("H",),
                "d + s_est_norm + H": ("s_est_norm", "H")}
    print("  l | " + " | ".join(f"{k:>34s}" for k in variants) + "   (baseline leaves, G [95%])")
    counts_pass = {k: 0 for k in variants}
    rej_full_b = {}
    for l in LAYERS:
        feats = features_b(fr, l)
        feats["s_est_norm"] = s_est_norm[l - LAYERS[0]]
        feats["H"] = H
        y = fr["s_kl"][l]
        r0 = boot.mean(y, np.ones(n, dtype=bool))
        row, cells = {}, []
        for k, extra in variants.items():
            base, full = BASE1 + extra, FULL1 + extra
            sb, _ = crossfit(feats, base, y, doc, fold, window=window)
            sf, _ = crossfit(feats, full, y, doc, fold, window=window)
            kb, kf = kept_mask(sb, Q), kept_mask(sf, Q)
            if k.startswith("a"):
                rej_full_b[l] = ~kf
            rb, rf = boot.mean(y, kb), boot.mean(y, kf)
            g = val(*gain(rf, rb))
            row[k] = dict(base_left=val(*ratio(rb, r0)), full_left=val(*ratio(rf, r0)), G=g)
            counts_pass[k] += int(g[0] >= 0.05 and g[1] > 0 and row[k]["full_left"][0] <= 0.95
                                  and row[k]["full_left"][2] < 1)
            cells.append(f"{row[k]['base_left'][0]:.3f} {g[0]:+.3f}[{g[1]:+.3f},{g[2]:+.3f}]")
        out["E3"][l] = row
        print(f"  {l:2d} | " + " | ".join(f"{c:>34s}" for c in cells))
    print("  layers passing at (0.05, 0.95): " + ", ".join(f"{k}: {v}/13" for k, v in counts_pass.items()))
    out["E3"]["n_pass_005_095"] = counts_pass

    print("\nE5  the norm of the estimate. Baseline leaves, G [95%] of the fuller flag, 20% rejection")
    pairs = {"e B1+norm vs B1": (BASE1, BASE1 + ("s_est_norm",)),
             "f B1+norm+D_h vs B1+norm": (BASE1 + ("s_est_norm",), BASE1 + ("s_est_norm", "D_h")),
             "g B1+norm+raw vs B1+norm": (BASE1 + ("s_est_norm",), BASE1 + ("s_est_norm", "raw_spread")),
             "h F1+norm vs F1": (FULL1, FULL1 + ("s_est_norm",)),
             "i FULL+norm vs BASE+norm (ens)": (U.BASE + ("est_norm",), U.FULL + ("est_norm",))}
    print("  l | " + " | ".join(f"{k:>32s}" for k in pairs))
    n_pass = {k: 0 for k in pairs}
    out["E5"] = {}
    for l in LAYERS:
        feats = features_b(fr, l)
        feats["s_est_norm"] = s_est_norm[l - LAYERS[0]]
        feats["est_norm"] = z["est_norm"][l - LAYERS[0]]
        row, cells = {}, []
        for k, (base, full) in pairs.items():
            y = fr["lens_kl"][l] if k.startswith("i") else fr["s_kl"][l]
            r0 = boot.mean(y, np.ones(n, dtype=bool))
            sb, _ = crossfit(feats, base, y, doc, fold, window=window)
            sf, _ = crossfit(feats, full, y, doc, fold, window=window)
            rb, rf = boot.mean(y, kept_mask(sb, Q)), boot.mean(y, kept_mask(sf, Q))
            g = val(*gain(rf, rb))
            row[k] = dict(base_left=val(*ratio(rb, r0)), full_left=val(*ratio(rf, r0)), G=g)
            n_pass[k] += int(g[0] >= 0.05 and g[1] > 0 and row[k]["full_left"][0] <= 0.95
                             and row[k]["full_left"][2] < 1)
            cells.append(f"{row[k]['base_left'][0]:.3f} {g[0]:+.3f}[{g[1]:+.3f},{g[2]:+.3f}]")
        out["E5"][l] = row
        print(f"  {l:2d} | " + " | ".join(f"{c:>32s}" for c in cells))
    print("  layers passing at (0.05, 0.95): " + ", ".join(f"{k}: {v}/13" for k, v in n_pass.items()))
    out["E5"]["n_pass_005_095"] = n_pass

    from scipy.stats import spearmanr
    print("\n  rank correlation of s_est_norm with: s_kl | D_h | raw_spread | H | ||h_L|| | ensemble est_norm"
          "   ||   partial, BASE1 fixed, of s_est_norm with: U_epi | U_epi/U_tot | D_h | D_z | raw_spread | s_kl")
    out["E5corr"] = {}
    for l in LAYERS:
        i = l - LAYERS[0]
        feats = features_b(fr, l)
        sn = s_est_norm[i]
        raw = [float(spearmanr(sn, v)[0]) for v in (fr["s_kl"][l], feats["D_h"], feats["raw_spread"], H,
                                                    z["target_norm"], z["est_norm"][i])]
        X = design([rankdata(feats[c]) / n - 0.5 for c in BASE1])
        rs = resid(rankdata(sn), X)
        par = [float(np.corrcoef(rs, resid(rankdata(v), X))[0, 1])
               for v in (feats["U_epi"], feats["U_epi/U_tot"], feats["D_h"], feats["D_z"],
                         feats["raw_spread"], fr["s_kl"][l])]
        out["E5corr"][l] = dict(raw=raw, partial=par)
        print(f"  {l:2d} | " + "  ".join(f"{v:+.2f}" for v in raw) + "   ||   " + "  ".join(f"{v:+.2f}" for v in par))

    print("\nE6  partial rank correlation with s_kl: BASE1 fixed -> BASE1 and s_est_norm fixed")
    names6 = DIS + ("raw_spread",)
    print("  l | " + " | ".join(f"{m:>14s}" for m in names6))
    out["E6"] = {}
    for l in LAYERS:
        feats = features_b(fr, l)
        feats["s_est_norm"] = s_est_norm[l - LAYERS[0]]
        ry = rankdata(fr["s_kl"][l])
        row = {}
        for tag, cols in (("BASE1", BASE1), ("BASE1+norm", BASE1 + ("s_est_norm",))):
            X = design([rankdata(feats[c]) / n - 0.5 for c in cols])
            t = resid(ry, X)
            row[tag] = {m: float(np.corrcoef(resid(rankdata(feats[m]), X), t)[0, 1]) for m in names6}
        out["E6"][l] = row
        print(f"  {l:2d} | " + " | ".join(f"{row['BASE1'][m]:+.2f} -> {row['BASE1+norm'][m]:+.2f}" for m in names6))

    print("\nE7  the two parts of D_h = raw_spread / est_norm. G [95%] against BASE1, 20% rejection")
    adds = {"+ raw_spread": ("raw_spread",), "+ D_h": ("D_h",), "+ s_est_norm": ("s_est_norm",),
            "+ s_est_norm + raw_spread": ("s_est_norm", "raw_spread")}
    print("  l | max rel. |D_h - raw/norm| | " + " | ".join(f"{k:>26s}" for k in adds))
    out["E7"] = {}
    for l in LAYERS:
        i = l - LAYERS[0]
        feats = features_b(fr, l)
        feats["s_est_norm"] = s_est_norm[i]
        rel = float(np.max(np.abs(feats["D_h"] - z["raw_spread"][i] / z["est_norm"][i]) / feats["D_h"]))
        y = fr["s_kl"][l]
        sb, _ = crossfit(feats, BASE1, y, doc, fold, window=window)
        rb = boot.mean(y, kept_mask(sb, Q))
        row = {"max_rel_diff": rel}
        for k, extra in adds.items():
            sf, _ = crossfit(feats, BASE1 + extra, y, doc, fold, window=window)
            row[k] = val(*gain(boot.mean(y, kept_mask(sf, Q)), rb))
        out["E7"][l] = row
        print(f"  {l:2d} | {rel:.1e} | " + " | ".join(
            f"{row[k][0]:+.3f}[{row[k][1]:+.3f},{row[k][2]:+.3f}]".rjust(26) for k in adds))

    print("\nE8  S5b fact prompts: partial rank correlation with KL; fixed U_ale, p_max, leverage -> "
          "the same and est_norm. Median over layers 8-20 (layers positive, of 13)")
    s5 = np.load(f"{U.RESULTS}/s5b_measures.npz")
    out["E8"] = {}

    def cubic(vs):
        cols = [np.ones(len(vs[0]))]
        for v in vs:
            cols += [v, v ** 2, v ** 3]
        return np.column_stack(cols)

    for ci, c in enumerate(s5["conds"]):
        for pi, pos in enumerate(s5["positions"]):
            got = {m: ([], []) for m in ("d_h", "epi", "raw_spread")}
            for l in LAYERS:
                g = {k: s5[k][ci, pi, l] for k in ("lens_kl", "ale", "pmax", "leverage", "est_norm",
                                                   "d_h", "epi", "raw_spread")}
                nn = len(g["lens_kl"])
                ry = rankdata(g["lens_kl"])
                for tag, cols in ((0, ("ale", "pmax", "leverage")), (1, ("ale", "pmax", "leverage", "est_norm"))):
                    X = cubic([rankdata(g[k]) / nn - 0.5 for k in cols])
                    t = resid(ry, X)
                    for m in got:
                        got[m][tag].append(float(np.corrcoef(resid(rankdata(g[m]), X), t)[0, 1]))
            key = f"{c}/{pos}"
            out["E8"][key] = {m: dict(before=got[m][0], after=got[m][1]) for m in got}
            print(f"  {str(c):7s} {str(pos):8s} | " + " | ".join(
                f"{m}: {np.median(got[m][0]):+.2f} ({sum(v > 0 for v in got[m][0])}) -> "
                f"{np.median(got[m][1]):+.2f} ({sum(v > 0 for v in got[m][1])})" for m in got))

    print("\nE4  overlap of the rejected 20% (Jaccard): BASE vs FULL (Part A) | FULL frozen (Part A) vs "
          "FULL1 cross-fitted (Part B)")
    for l in LAYERS:
        j = jaccard(rej_full_a[l], rej_full_b[l])
        out["E4"][l]["jaccard_rejected_FULL_A_FULL1_B"] = j
        print(f"  {l:2d} | {out['E4'][l]['jaccard_rejected_BASE_FULL']:.2f} | {j:.2f}")

    diagnostics = fold_diagnostics(doc, window, fold)
    write_diagnostics(f"{U.REVISION_RESULTS}/a1_fresh_explore.folds.json", diagnostics)
    out["fold_diagnostics"] = diagnostics
    Path(U.REVISION_RESULTS).mkdir(parents=True, exist_ok=True)
    with open(f"{U.REVISION_RESULTS}/a1_fresh_explore.json", "w") as f:
        json.dump({k: {str(a): b for a, b in v.items()} for k, v in out.items()}, f, indent=1, allow_nan=False)
    print(f"\nwritten {U.REVISION_RESULTS}/a1_fresh_explore.json")


if __name__ == "__main__":
    main()
