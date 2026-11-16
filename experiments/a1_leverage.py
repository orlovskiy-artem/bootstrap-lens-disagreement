"""A1 next step, first answer from data on disk (no model run). Exploratory.

Question: does lens disagreement predict the lens's reading error KL(model || lens)
beyond the leverage of the state and the rarity of the tokens being read?

Rule, written before the run (S0/S1 thresholds): a measure "survives" a control set if
its partial Spearman rho with reading error is >= 0.10 with the 95% interval above zero
at 7 or more of layers 8-20. Correlations are within relation, as in s1_analysis.py.

    C0  nothing
    C1  U_ale                                  (the S0 statement of A1)
    C2  U_ale + leverage
    C3  C2 + token rarity (K1 of S1)
    C4  C3 + the model's own output entropy    (final position only: that entropy is
                                                the model's at the final position)
"""
import json, sys
import numpy as np
sys.path.insert(0, "experiments")
from s1_analysis import FactBootstrap, rank_within, INTEREST

z = np.load("results/phaseA/s1_measures.npz")
spec = json.load(open("results/phaseA/s1_facts.json"))
by_id = {f["id"]: f for f in spec["facts"]}
props = list(spec["templates"])
rel = np.array([props.index(by_id[int(i)]["prop"]) for i in z["ids"]])
layers = [l for l in range(z["epi"].shape[1]) if l in INTEREST]
MEAS = ("U_epi", "U_epi/U_tot", "D_h", "D_z")

def summ(rows):
    r = np.array(rows)
    ok = int(((r[:, 0] >= 0.10) & (r[:, 1] > 0)).sum())
    neg = int(((r[:, 0] <= -0.10) & (r[:, 2] < 0)).sum())
    return f"{np.median(r[:,0]):+.2f} [{r[:,0].min():+.2f},{r[:,0].max():+.2f}] {ok:2d}/13" + (f" (neg {neg})" if neg else "")

for pi, pos in enumerate(("subject", "final")):
    mask = z[f"sink_{pos}"] == 0
    boot = FactBootstrap(rel, mask, 1000)
    rs = lambda x: rank_within(np.asarray(x, dtype=np.float64), rel, mask)
    k1 = [rs(z["n_subj_tok"]), rs(z["subj_logfreq_mean"]), rs(z["subj_logfreq_min"])]
    if pos == "subject":
        k1.append(rs(z["subj_logfreq_last"]))
    ent = rs(z["model_ent"])
    csets = ["C0", "C1", "C2", "C3"] + (["C4"] if pos == "final" else [])
    rows = {c: {m: [] for m in MEAS} for c in csets}
    lev_rows = {k: [] for k in ("lev|ale", "lev|ale,D_h", "lev|ale,D_z", "lev|ale,U_epi", "lev|ale,all4")}
    coll = {m: [] for m in MEAS}
    for l in layers:
        epi, tot = z["epi"][pi, l], z["tot"][pi, l]
        ale, lev, kl = rs(z["ale"][pi, l]), rs(z["leverage"][pi, l]), rs(z["lens_kl"][pi, l])
        ms = {"U_epi": rs(epi), "U_epi/U_tot": rs(epi / tot), "D_h": rs(z["d_h"][pi, l]), "D_z": rs(z["d_z"][pi, l])}
        cov = {"C0": [], "C1": [ale], "C2": [ale, lev], "C3": [ale, lev] + k1, "C4": [ale, lev] + k1 + [ent]}
        for c in csets:
            for m in MEAS:
                rows[c][m].append(boot.partial(ms[m], kl, cov[c]))
        lev_rows["lev|ale"].append(boot.partial(lev, kl, [ale]))
        lev_rows["lev|ale,D_h"].append(boot.partial(lev, kl, [ale, ms["D_h"]]))
        lev_rows["lev|ale,D_z"].append(boot.partial(lev, kl, [ale, ms["D_z"]]))
        lev_rows["lev|ale,U_epi"].append(boot.partial(lev, kl, [ale, ms["U_epi"]]))
        lev_rows["lev|ale,all4"].append(boot.partial(lev, kl, [ale] + list(ms.values())))
        for m in MEAS:
            coll[m].append(boot.partial(ms[m], lev, []))
    print(f"\n=== {pos} position, n = {int(mask.sum())}; cells: median rho [min,max] over layers 8-20, layers passing")
    print(f"{'':6s}" + "".join(f"{m:>34s}" for m in MEAS))
    for c in csets:
        print(f"{c:6s}" + "".join(f"{summ(rows[c][m]):>34s}" for m in MEAS))
    print("  leverage -> reading error:")
    for k, v in lev_rows.items():
        print(f"    {k:16s} {summ(v)}")
    print("  rho(measure, leverage), nothing held fixed: " + "  ".join(f"{m} {np.median([r[0] for r in coll[m]]):+.2f}" for m in MEAS))
    for c in ("C2", "C3"):
        print(f"  per layer {c}: " + " | ".join(f"{m} " + " ".join(f"{r[0]:+.2f}" for r in rows[c][m]) for m in ("U_epi", "D_h", "D_z")))
