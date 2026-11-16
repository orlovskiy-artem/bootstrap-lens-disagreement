"""EXPLORATORY, after the Codex review of 2026-11-12 (sixth message). Stored arrays only.

D. What each registered gain is made of: KL = cross-entropy - model entropy. For the kept sets of the
   two models of a comparison: change in retained KL, change in retained cross-entropy [95%], mean model
   entropy of the two kept sets, share of the KL change that comes from cross-entropy.
E. Codex's direction test: within 20 bins of the true final norm, rank correlation of the estimate's
   norm with the cosine between the estimate and the final state.
F. The ensemble's gain when the model's output entropy is already in the baseline (oracle-side).
G. Bootstrap members: distinct chunks and effective sample size.
"""
import json
import numpy as np
from scipy.stats import spearmanr

R = "results/phaseA"
zf = np.load(f"{R}/a1_fresh_measures.npz")
zn = np.load(f"{R}/a1_norm_measures.npz")
cnt = np.load(f"{R}/token_counts_fit_docs.npy")
lcf = np.log1p(cnt[zf["token"]].astype(float))
lcn = np.log1p(cnt[zn["token"]].astype(float))
doc, window = zn["doc"], zn["window"]
tn, ment = zn["target_norm"], zn["model_ent"]


def tr(train, x):
    s = np.sort(train)
    return np.searchsorted(s, x, side="right") / len(s) - 0.5


def des(vs):
    c = [np.ones(len(vs[0]))]
    for v in vs:
        c += [v, v ** 2, v ** 3]
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            c.append(vs[i] * vs[j])
    return np.column_stack(c)


def kept(score, q=0.2):
    k = len(score) - int(round(q * len(score)))
    m = np.zeros(len(score), bool)
    m[np.argsort(score, kind="stable")[:k]] = True
    return m


docs, inv = np.unique(doc, return_inverse=True)
W = np.random.default_rng(0).multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=500).astype(float)


def bmean(y, mask):
    m = mask.astype(float)
    sy = np.bincount(inv, weights=y * m, minlength=len(docs))
    sm = np.bincount(inv, weights=m, minlength=len(docs))
    return sy.sum() / sm.sum(), (W @ sy) / (W @ sm)


def gain(y, k_new, k_base):
    a, b = bmean(y, k_new), bmean(y, k_base)
    g = 1 - a[1] / b[1]
    return 1 - a[0] / b[0], np.percentile(g, 2.5), np.percentile(g, 97.5)


def fmt(g):
    return f"{100 * g[0]:+5.1f}%[{100 * g[1]:+5.1f},{100 * g[2]:+5.1f}]"


def decomp(kl, k_new, k_base):
    ce = kl + ment
    dkl = kl[k_new].mean() - kl[k_base].mean()
    dce = ce[k_new].mean() - ce[k_base].mean()
    return (f"KL {fmt(gain(kl, k_new, k_base))}  CE {fmt(gain(ce, k_new, k_base))}  "
            f"H kept {ment[k_base].mean():.3f}->{ment[k_new].mean():.3f}  share from CE {dce / dkl:+.2f}")


perm = np.random.default_rng(0).permutation(len(docs))
fo = np.empty(len(docs), np.int64)
fo[perm] = np.arange(len(docs)) % 5
fold = fo[np.searchsorted(docs, doc)]


def crossfit(cols, y):
    p = np.empty(len(y))
    for kf in range(5):
        te = fold == kf
        trn = (fold != kf) & ~np.isin(window, np.unique(window[te]))
        beta = np.linalg.lstsq(des([tr(c[trn], c[trn]) for c in cols]), y[trn], rcond=None)[0]
        p[te] = des([tr(c[trn], c[te]) for c in cols]) @ beta
    return p


def feats(z, i, lc, lev, pre=""):
    g = lambda k: z[pre + k][i]
    return dict(base=[g("s_ent"), g("s_pmax"), g("s_margin"), lev, lc],
                dis=[g("epi"), g("epi") / g("tot"), g("d_h"), g("d_z")],
                norm=[g("s_est_norm")], cnorm=[g("s_cnorm")] if pre + "s_cnorm" in z.files else [],
                y=g("s_kl"), eh=g("s_e_h"))


print("D1. PART R kept sets (frozen on a1_fresh), q = 0.20")
for l in range(8, 21):
    i = l - 8
    ff, fn = feats(zf, i, lcf, zf["leverage"][i]), feats(zn, i, lcn, zn["leverage"][i])
    k = {}
    for nm, sel in dict(B1=("base",), B1n=("base", "norm"), F1=("base", "dis"), F1n=("base", "dis", "norm")).items():
        cf, cn = sum((ff[s] for s in sel), []), sum((fn[s] for s in sel), [])
        beta = np.linalg.lstsq(des([tr(a, a) for a in cf]), ff["y"], rcond=None)[0]
        k[nm] = kept(des([tr(a, b) for a, b in zip(cf, cn)]) @ beta)
    y = fn["y"]
    print(f"  {l:2d} R-i   {decomp(y, k['B1n'], k['B1'])}")
    print(f"     R-ii  {decomp(y, k['F1n'], k['B1n'])}")
    print(f"     R-iii {decomp(y, k['F1'], k['B1'])}")

print("\nD2. PART X kept sets (purged cross-fit), q = 0.20; and F: the ensemble with the model's entropy in the baseline")
LAY = (8, 14, 19)
for lens, pre in (("ridge", ""), ("KL", "kl_")):
    for j, l in enumerate(LAY):
        f = feats(zn, (l - 8) if pre == "" else j, lcn, zn["leverage"][l - 8], pre)
        y, B, N, D = f["y"], f["base"], f["norm"] + f["cnorm"], f["dis"]
        k = {nm: kept(crossfit(c, y)) for nm, c in dict(B0=B, BN=B + N, F0=B + D, FN=B + N + D,
                                                        BNE=B + N + [ment], FNE=B + N + D + [ment]).items()}
        print(f"  {lens:5s} {l:2d} X-i   {decomp(y, k['BN'], k['B0'])}")
        print(f"           X-ii  {decomp(y, k['FN'], k['BN'])}")
        print(f"           X-iii {decomp(y, k['F0'], k['B0'])}")
        print(f"           F: FN+E vs BN+E  KL {fmt(gain(y, k['FNE'], k['BNE']))}")

print("\nE. DIRECTION: within 20 bins of the true final norm, Spearman(estimate norm, cosine(estimate, final state))")
for lens, pre in (("ridge", ""), ("KL", "kl_")):
    for j, l in enumerate(LAY):
        f = feats(zn, (l - 8) if pre == "" else j, lcn, zn["leverage"][l - 8], pre)
        n, eh = f["norm"][0], f["eh"]
        cos = (tn ** 2 + n ** 2 - (eh * tn) ** 2) / (2 * tn * n)
        edges = np.quantile(tn, np.linspace(0, 1, 21))
        b = np.clip(np.searchsorted(edges, tn, side="right") - 1, 0, 19)
        r = np.array([spearmanr(n[b == d], cos[b == d]).statistic for d in range(20)])
        rk = np.array([spearmanr(n[b == d], f["y"][b == d]).statistic for d in range(20)])
        print(f"  {lens:5s} {l:2d}: mean cosine {cos.mean():.3f} | with cosine: positive in {(r > 0).sum()}/20 bins, "
              f"median {np.median(r):+.3f} | with the KL: negative in {(rk < 0).sum()}/20 bins, median {np.median(rk):+.3f}")

print("\nG. BOOTSTRAP MEMBERS (32 chunks)")
c = np.array(json.loads(str(zn["config"]))["kl_lens_meta"]["bootstrap_counts"], float)
ess = c.sum(1) ** 2 / (c ** 2).sum(1) / c.shape[1]
print(f"  distinct chunks per member: {int((c > 0).sum(1).min())} to {int((c > 0).sum(1).max())}; "
      f"effective sample size / all-data: {ess.min():.2f} to {ess.max():.2f}")

print("\nH. CROSS-ENTROPY AS THE TARGET (risk models fitted to cross-entropy = KL + model entropy; purged cross-fit, q = 0.20)")
print("   lens layer | R(0.2)/R(0): B0 BN F0 FN oracle | BN vs B0 | FN vs BN | F0 vs B0 | out-of-fold R^2 B0 BN F0 FN")
for lens, pre in (("ridge", ""), ("KL", "kl_")):
    for j, l in enumerate(LAY):
        f = feats(zn, (l - 8) if pre == "" else j, lcn, zn["leverage"][l - 8], pre)
        y, B, N, D = f["y"] + ment, f["base"], f["norm"] + f["cnorm"], f["dis"]
        p = {nm: crossfit(c, y) for nm, c in dict(B0=B, BN=B + N, F0=B + D, FN=B + N + D).items()}
        k = {nm: kept(v) for nm, v in p.items()}
        r0 = y.mean()
        r2 = lambda v: 1 - ((y - v) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f"  {lens:5s} {l:2d} | " + " ".join(f"{y[k[nm]].mean() / r0:.3f}" for nm in k) + f" {y[kept(y)].mean() / r0:.3f}"
              f" | {fmt(gain(y, k['BN'], k['B0']))} | {fmt(gain(y, k['FN'], k['BN']))} | {fmt(gain(y, k['F0'], k['B0']))} | "
              + " ".join(f"{r2(v):.3f}" for v in p.values()))
