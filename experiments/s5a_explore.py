"""S5a, EXPLORATORY — written after the pre-registered reading (s5a_analysis.py) was seen.

The pre-registered verdict was NEITHER because every measure changes sign with
depth at the last prompt token: higher when told at layers 8-13, lower from layer
16. Nothing here enters that verdict. These computations use only the stored
measurements and ask what the two halves are:

    E1  where the lens starts to see the answer: lens loss on the object's first
        token, and the lens's reading error KL(model ‖ lens), told against other
    E2  R2 with the lens's reading error also held fixed. A1 (docs/11) says
        disagreement tracks reading error; does being told move disagreement
        beyond that?
    E3  told against alone, and other against alone (R2)
    E4  a pre/post split of the layers of interest at the layer where E1 puts the
        answer's arrival, with the same label rule applied to each half

Statistics, ranks and intervals as in s5a_analysis.py.
"""

from __future__ import annotations

import json

import numpy as np

from s1_analysis import EPI_MEASURES, INTEREST, rank_within
from s5a_analysis import PooledBootstrap, cubic, label

z, z1 = np.load("results/phaseA/s5a_measures.npz"), np.load("results/phaseA/s1_measures.npz")
spec = json.load(open("results/phaseA/s1_facts.json"))
by_id = {f["id"]: f for f in spec["facts"]}
props = list(spec["templates"])
rel = np.array([props.index(by_id[int(i)]["prop"]) for i in z["ids"]])
n = len(rel)
layers = list(range(z["epi"].shape[2]))
rel2 = np.tile(rel, 2)
star = lambda c: f"{c[0]:+.2f}{'*' if c[1] > 0 or c[2] < 0 else ' '}"


def meas(src, pi, l, c=None):
    g = (lambda k: src[k][c, pi, l]) if c is not None else (lambda k: src[k][pi, l])
    return {"U_ale": g("ale"), "U_epi": g("epi"), "U_epi/U_tot": g("epi") / g("tot"),
            "D_h": g("d_h"), "D_z": g("d_z"), "kl": g("lens_kl"), "nll": g("lens_nll"),
            "lev": g("leverage"), "e_h": g("e_h"), "top1": g("top1_match")}


out = {}
for pi, pos in ((1, "final"), (0, "subject")):
    mask = (z[f"sink_{pos}"][0] == 0) & (z[f"sink_{pos}"][1] == 0) & (z1[f"sink_{pos}"] == 0)
    mask2 = np.tile(mask, 2)
    boot = PooledBootstrap(rel, mask, 1000)
    rs2 = lambda x, y: rank_within(np.concatenate([x, y]).astype(np.float64), rel2, mask2)
    cond = rs2(np.ones(n), np.zeros(n))
    tab = {k: {} for k in ("kl_r1", "nll_r1", "eh_r1", "med_nll_told", "med_nll_other", "top1_told",
                           "top1_other", "med_kl_told", "med_kl_other")}
    e2 = {m: {} for m in EPI_MEASURES}
    e2b = {m: {} for m in EPI_MEASURES}
    ta = {m: {} for m in EPI_MEASURES}
    oa = {m: {} for m in EPI_MEASURES}
    for l in layers:
        t, o, a = meas(z, pi, l, 0), meas(z, pi, l, 1), meas(z1, pi, l)
        s = str(l)
        tab["kl_r1"][s] = boot.rank_biserial(t["kl"] - o["kl"])
        tab["nll_r1"][s] = boot.rank_biserial(t["nll"] - o["nll"])
        tab["eh_r1"][s] = boot.rank_biserial(t["e_h"] - o["e_h"])
        for k, v in (("med_nll_told", t["nll"]), ("med_nll_other", o["nll"]), ("med_kl_told", t["kl"]),
                     ("med_kl_other", o["kl"]), ("top1_told", t["top1"]), ("top1_other", o["top1"])):
            tab[k][s] = float(np.median(v[mask]) if k.startswith("med") else v[mask].mean())
        ale, kl, lev = rs2(t["U_ale"], o["U_ale"]), rs2(t["kl"], o["kl"]), rs2(t["lev"], o["lev"])
        ale_ta, ale_oa = rs2(t["U_ale"], a["U_ale"]), rs2(o["U_ale"], a["U_ale"])
        for m in EPI_MEASURES:
            e2[m][s] = boot.partial(rs2(t[m], o[m]), cond, cubic(ale) + cubic(kl))
            e2b[m][s] = boot.partial(rs2(t[m], o[m]), cond, cubic(ale) + cubic(kl) + cubic(lev))
            ta[m][s] = boot.partial(rs2(t[m], a[m]), cond, cubic(ale_ta))
            oa[m][s] = boot.partial(rs2(o[m], a[m]), cond, cubic(ale_oa))
    out[pos] = dict(tab=tab, e2=e2, e2b=e2b, told_vs_alone=ta, other_vs_alone=oa)

    print(f"\n=== {pos} position, n = {int(mask.sum())}  (* = 95% interval excludes zero)")
    print("E1  lens loss on the object's first token (median nats) | lens top-1 = model top-1 | "
          "reading error KL: median, and R1 of told − other" if pos == "final" else
          "E1  lens loss on the next token (median nats) | lens top-1 = model top-1 | reading error "
          "KL: median, and R1 of told − other")
    print(f"{'layer':>5} {'nll told':>9} {'nll other':>10} {'top1 told':>10} {'top1 other':>11} "
          f"{'KL told':>8} {'KL other':>9} {'R1 KL':>8} {'R1 e_h':>8}")
    for l in layers:
        s = str(l)
        print(f"{l:>5} {tab['med_nll_told'][s]:>9.2f} {tab['med_nll_other'][s]:>10.2f} "
              f"{tab['top1_told'][s]:>10.2f} {tab['top1_other'][s]:>11.2f} {tab['med_kl_told'][s]:>8.2f} "
              f"{tab['med_kl_other'][s]:>9.2f} {star(tab['kl_r1'][s]):>8} {star(tab['eh_r1'][s]):>8}")
    for title, table in (("E2  told against other, lens entropy AND reading error held fixed", e2),
                         ("E2b the same with leverage also held fixed", e2b),
                         ("E3  told against alone, lens entropy held fixed", ta),
                         ("E3  other against alone, lens entropy held fixed", oa)):
        print(f"\n{title}")
        print(f"{'layer':>5} " + " ".join(f"{m:>12}" for m in EPI_MEASURES))
        for l in layers:
            print(f"{l:>5} " + " ".join(f"{star(table[m][str(l)]):>12}" for m in EPI_MEASURES))

json.dump(out, open("results/phaseA/s5a_explore.json", "w"), indent=1)

# ---- E4: the pre-registered label rule on each half of the layers of interest ------------
res = json.load(open("results/phaseA/s5a_summary.json"))["results"]
print("\nE4  label rule applied to two halves of the layers of interest (final position, R2)")
for name, half in (("layers 8-13", range(8, 14)), ("layers 14-20", range(14, 21)), ("layers 16-20", range(16, 21))):
    for src, tag in ((res["final"]["R2"], "R2        "), (out["final"]["e2"], "R2+KL     ")):
        cells = []
        for m in EPI_MEASURES:
            v = label([tuple(src[m][str(l)]) for l in half])
            cells.append(f"{m} {v['reading']} ({v['median']:+.2f})")
        print(f"  {name:<13} {tag} " + "; ".join(cells))

# ---- E5: added after the review by Codex (gpt-6.1-sol), which pointed out that KL is not the
# only measure of the lens's error. KL(model ‖ lens) = cross-entropy(model, lens) − H(model), and
# being told lowers H(model) sharply, so KL can rise while the lens gets closer. ---------------
from s1_analysis import FactBootstrap

pi, mask = 1, np.ones(n, dtype=bool)
mask2 = np.tile(mask, 2)
boot = PooledBootstrap(rel, mask, 1000)
rs2 = lambda x, y: rank_within(np.concatenate([x, y]).astype(np.float64), rel2, mask2)
cond, ent2 = rs2(np.ones(n), np.zeros(n)), rs2(z["model_ent"][0], z["model_ent"][1])
print("\nE5  last prompt token. R1 (told − other) of three measures of the lens's error, then the "
      "association of D_h and of U_epi with being told, holding fixed:")
print("    a = U_ale;  b = a + state error e_h;  c = a + cross-entropy;  d = a + leverage + model "
      "entropy + KL;  e = d + e_h")
print(f"{'layer':>5} {'KL':>7} {'cross-ent':>10} {'e_h':>7} |  D_h: " + " ".join(f"{c:>6}" for c in "abcde")
      + "  |  U_epi: " + " ".join(f"{c:>6}" for c in "abcde"))
e5 = {}
for l in [l for l in layers if l in INTEREST]:
    g = lambda k, c: z[k][c, pi, l]
    ce_t, ce_o = g("lens_kl", 0) + z["model_ent"][0], g("lens_kl", 1) + z["model_ent"][1]
    ale, eh, kl, lev = (rs2(g(k, 0), g(k, 1)) for k in ("ale", "e_h", "lens_kl", "leverage"))
    ce = rs2(ce_t, ce_o)
    sets = (cubic(ale), cubic(ale) + cubic(eh), cubic(ale) + cubic(ce),
            cubic(ale) + cubic(lev) + cubic(ent2) + cubic(kl),
            cubic(ale) + cubic(lev) + cubic(ent2) + cubic(kl) + cubic(eh))
    r1 = [boot.rank_biserial(a - b) for a, b in ((g("lens_kl", 0), g("lens_kl", 1)), (ce_t, ce_o),
                                                 (g("e_h", 0), g("e_h", 1)))]
    cells = {name: [boot.partial(rs2(g(key, 0), g(key, 1)), cond, cv) for cv in sets]
             for name, key in (("D_h", "d_h"), ("U_epi", "epi"))}
    e5[str(l)] = dict(r1_kl=r1[0], r1_ce=r1[1], r1_eh=r1[2], **cells)
    print(f"{l:>5} {star(r1[0]):>7} {star(r1[1]):>10} {star(r1[2]):>7} |       "
          + " ".join(f"{star(c):>6}" for c in cells["D_h"]) + "  |         "
          + " ".join(f"{star(c):>6}" for c in cells["U_epi"]))

print("\nE5  does A1 hold inside each condition? Partial ρ of D_h with the lens's error, U_ale held "
      "fixed, last prompt token")
fb = FactBootstrap(rel, mask, 1000)
rs = lambda x: rank_within(np.asarray(x, dtype=np.float64), rel, mask)
print(f"{'layer':>5} " + " ".join(f"{c + ' ' + e:>12}" for c in ("told", "other", "alone") for e in ("KL", "e_h")))
within = {}
for l in [l for l in layers if l in INTEREST]:
    row = []
    for src, c in ((z, 0), (z, 1), (z1, None)):
        get = (lambda k: src[k][c, pi, l]) if c is not None else (lambda k: src[k][pi, l])
        a, d = rs(get("ale")), rs(get("d_h"))
        row += [fb.partial(d, rs(get("lens_kl")), cubic(a)), fb.partial(d, rs(get("e_h")), cubic(a))]
    within[str(l)] = row
    print(f"{l:>5} " + " ".join(f"{star(c):>12}" for c in row))
out["e5"] = dict(final=e5, within=within)
json.dump(out, open("results/phaseA/s5a_explore.json", "w"), indent=1)
