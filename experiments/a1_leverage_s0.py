"""A1 on natural text: does lens disagreement predict the lens's reading error
KL(model ‖ lens) beyond the leverage of the state?

The 49,152 held-out positions of S0 (results/phaseA/s0_measures.npz) with the
leverage added by experiments/s0_leverage.py. experiments/a1_leverage.py asked the
same on the S1 fact prompts.

Rule, written before leverage was computed on these positions (S0/S1 thresholds):
a measure "survives" a control set if its partial Spearman ρ with reading error is
≥ 0.10 with the 95% interval above zero at 7 or more of layers 8-20.

    C1   U_ale                                    (the S0 statement of A1)
    C2   U_ale + leverage
    C3   C2 + log frequency of the current token in the lens's fitting documents
    C4   C3 + the model's own output entropy

"Given C": both sides are ranked over all positions and regressed on a cubic
polynomial of the rank of every variable in C. S0 used 50 quantile bins of U_ale
instead; that does not extend to four variables, so C1 is computed both ways and
the two are printed side by side. Intervals: 500 resamples of documents, ranks and
fits held fixed, as in S0.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.stats import rankdata

from s0_analysis import INTEREST, MEASURES, DocBootstrap, measures, qbins

SETS = ("C1", "C2", "C3", "C4")


def urank(x):
    r = rankdata(x)
    return (r - r.mean()) / len(r)


def resid(y, covs):
    x = np.column_stack([np.ones(len(y))] + [c ** k for c in covs for k in (1, 2, 3)])
    return y - x @ np.linalg.lstsq(x, y, rcond=None)[0]


def summ(rows):
    r = np.array(rows)
    ok = int(((r[:, 0] >= 0.10) & (r[:, 1] > 0)).sum())
    neg = int(((r[:, 0] <= -0.10) & (r[:, 2] < 0)).sum())
    return (f"{np.median(r[:, 0]):+.2f} [{r[:, 0].min():+.2f},{r[:, 0].max():+.2f}] {ok:2d}/{len(r)}"
            + (f" (neg {neg})" if neg else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", default="results/phaseA/s0_measures.npz")
    ap.add_argument("--leverage", default="results/phaseA/s0_leverage.npz")
    ap.add_argument("--token-counts", default="results/phaseA/token_counts_fit_docs.npy")
    ap.add_argument("--out", default="results/phaseA/a1_leverage_s0.json")
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args()

    z, zl = np.load(args.measures), np.load(args.leverage)
    assert np.array_equal(z["window"], zl["window"]) and np.array_equal(z["pos"], zl["pos"])
    layers = [int(l) for l in z["layers"]]
    interest = [l for l in layers if l in INTEREST]
    boot = DocBootstrap(z["doc"], args.boot)
    freq = urank(np.log1p(np.load(args.token_counts)[z["token"]]))
    ent = urank(z["model_ent"])

    rows = {c: {m: [] for m in MEASURES} for c in SETS + ("C1 bins",)}
    lev_rows = {k: [] for k in ("given U_ale", "given U_ale, D_h", "given U_ale, D_z",
                                "given U_ale, U_epi", "given U_ale, all four")}
    coll = {m: [] for m in MEASURES}
    per_layer = {}
    for l in interest:
        li = layers.index(l)
        ms = {m: urank(v) for m, v in measures(z, "main", li).items()}
        ale, lev, kl = urank(z["main_ale"][li]), urank(zl["leverage"][li]), urank(z["main_lens_kl"][li])
        cov = {"C1": [ale], "C2": [ale, lev], "C3": [ale, lev, freq], "C4": [ale, lev, freq, ent]}
        per_layer[l] = {}
        for c in SETS:
            rk = resid(kl, cov[c])
            for m in MEASURES:
                rows[c][m].append(boot.corr(resid(ms[m], cov[c]), rk))
                per_layer[l][f"{c} {m}"] = rows[c][m][-1]
        cell = qbins(z["main_ale"][li], 50)
        for m, v in measures(z, "main", li).items():
            rows["C1 bins"][m].append(boot.partial(v, z["main_lens_kl"][li], cell))
            coll[m].append(boot.corr(ms[m], lev))
        for key, cv in (("given U_ale", [ale]), ("given U_ale, D_h", [ale, ms["D_h"]]),
                        ("given U_ale, D_z", [ale, ms["D_z"]]), ("given U_ale, U_epi", [ale, ms["U_epi"]]),
                        ("given U_ale, all four", [ale] + list(ms.values()))):
            lev_rows[key].append(boot.corr(resid(lev, cv), resid(kl, cv)))
            per_layer[l][f"leverage {key}"] = lev_rows[key][-1]

    n, n_docs = len(z["doc"]), len(np.unique(z["doc"]))
    print(f"A1 beyond leverage on {n} held-out positions from {n_docs} documents; cells: median ρ "
          f"[min,max] over layers {interest[0]}-{interest[-1]}, layers passing")
    print(f"{'':8s}" + "".join(f"{m:>32s}" for m in MEASURES))
    for c in ("C1 bins",) + SETS:
        print(f"{c:8s}" + "".join(f"{summ(rows[c][m]):>32s}" for m in MEASURES))
    print("\nleverage against reading error:")
    for k, v in lev_rows.items():
        print(f"  {k:24s} {summ(v)}")
    print("\nρ(measure, leverage), nothing held fixed: "
          + "  ".join(f"{m} {np.median([r[0] for r in coll[m]]):+.2f}" for m in MEASURES))
    for c in ("C2", "C3"):
        print(f"\nper layer, {c}:")
        for m in MEASURES:
            print(f"  {m:<12} " + " ".join(f"{r[0]:+.2f}" for r in rows[c][m]))
    print("\nper layer, leverage given U_ale | given U_ale and D_h:")
    print("  " + " ".join(f"{r[0]:+.2f}" for r in lev_rows["given U_ale"]))
    print("  " + " ".join(f"{r[0]:+.2f}" for r in lev_rows["given U_ale, D_h"]))

    with open(args.out, "w") as f:
        json.dump(dict(n=n, n_docs=n_docs, layers=interest, boot=args.boot, per_layer=per_layer), f, indent=1)


if __name__ == "__main__":
    main()
