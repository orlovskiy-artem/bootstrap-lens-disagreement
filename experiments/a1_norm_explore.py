"""EXPLORATORY (written after the registered results were seen). Stored arrays only.

A. Shrinkage: is the estimate's norm a readout of its own squared error?
B. Mediation: what the norm adds once the true final norm / the model's entropy is known (oracle-side).
C. Cross-construction: single-translator features of the OTHER lens as a cheap baseline; what the
   ensemble adds beyond them; each disagreement measure alone beyond the norms.
"""
import numpy as np
from scipy.stats import spearmanr

R = "results/phaseA"
zn = np.load(f"{R}/a1_norm_measures.npz")
cnt = np.load(f"{R}/token_counts_fit_docs.npy")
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
    return f"{1 - a[0] / b[0]:+.3f}[{np.percentile(g, 2.5):+.3f},{np.percentile(g, 97.5):+.3f}]"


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


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def F(pre, i, l):
    g = lambda k: zn[pre + k][i]
    return dict(base=[g("s_ent"), g("s_pmax"), g("s_margin"), zn["leverage"][l - 8], lcn],
                own=[g("s_ent"), g("s_pmax"), g("s_margin")],
                norms=[g("s_est_norm"), g("s_cnorm")], norm=g("s_est_norm"),
                dis=dict(epi=g("epi"), ratio=g("epi") / g("tot"), dh=g("d_h"), dz=g("d_z")),
                y=g("s_kl"), eh=g("s_e_h"))


LAY = (8, 14, 19)
print("A. SHRINKAGE — per lens and layer: Spearman(norm, rel. error in h), Spearman(norm/target_norm, rel. error),"
      " Spearman(rel. error, KL), Spearman(norm, KL); then by decile of the estimate's norm:")
print("   mean ||t||^2, mean ||est||^2, mean ||t-est||^2, mean (||t||^2-||est||^2), mean KL")
for lens, pre in (("ridge", ""), ("KL", "kl_")):
    for j, l in enumerate(LAY):
        f = F(pre, (l - 8) if pre == "" else j, l)
        n, eh, y = f["norm"], f["eh"], f["y"]
        se = (eh * tn) ** 2
        sp = lambda a, b: spearmanr(a, b).statistic
        print(f"  {lens:5s} {l:2d}: {sp(n, eh):+.3f} {sp(n / tn, eh):+.3f} {sp(eh, y):+.3f} {sp(n, y):+.3f}"
              f" | mean ||t-est||^2 {se.mean():.1f} vs mean(||t||^2-||est||^2) {(tn ** 2 - n ** 2).mean():.1f}")
        edges = np.quantile(n, np.linspace(0, 1, 11))
        b = np.clip(np.searchsorted(edges, n, side="right") - 1, 0, 9)
        for d in range(10):
            m = b == d
            print(f"      d{d}: {np.mean(tn[m] ** 2):8.1f} {np.mean(n[m] ** 2):8.1f} {se[m].mean():8.1f}"
                  f" {np.mean(tn[m] ** 2 - n[m] ** 2):8.1f} {y[m].mean():7.3f}")

print("\nB. MEDIATION (purged cross-fit, G(0.20) [95%]); T = true final norm, E = model entropy (oracle-side)")
print("   lens layer | BN vs B0 | B0+T vs B0 | B0+T+norms vs B0+T | B0+E vs B0 | B0+E+norms vs B0+E |"
      " out-of-fold R^2 of T from B0, BN | of E from B0, BN")
for lens, pre in (("ridge", ""), ("KL", "kl_")):
    for j, l in enumerate(LAY):
        f = F(pre, (l - 8) if pre == "" else j, l)
        y, B, N = f["y"], f["base"], f["norms"]
        k = {nm: kept(crossfit(c, y)) for nm, c in dict(B0=B, BN=B + N, BT=B + [tn], BTN=B + [tn] + N,
                                                        BE=B + [ment], BEN=B + [ment] + N).items()}
        rt = [r2(tn, crossfit(c, tn)) for c in (B, B + N)]
        re = [r2(ment, crossfit(c, ment)) for c in (B, B + N)]
        print(f"  {lens:5s} {l:2d} | {gain(y, k['BN'], k['B0'])} | {gain(y, k['BT'], k['B0'])} |"
              f" {gain(y, k['BTN'], k['BT'])} | {gain(y, k['BE'], k['B0'])} | {gain(y, k['BEN'], k['BE'])} |"
              f" {rt[0]:.3f} {rt[1]:.3f} | {re[0]:.3f} {re[1]:.3f}")

print("\nC. CROSS-CONSTRUCTION (purged cross-fit, G(0.20) [95%]); O = the other lens's single-translator"
      " entropy, top prob., margin, raw norm")
print("   lens layer | BN+O vs BN | FN vs BN | FN+O vs BN+O | BN + one measure vs BN: epi, ratio, D_h, D_z")
for lens, pre, opre in (("ridge", "", "kl_"), ("KL", "kl_", "")):
    for j, l in enumerate(LAY):
        f = F(pre, (l - 8) if pre == "" else j, l)
        o = F(opre, (l - 8) if opre == "" else j, l)
        y, BN = f["y"], f["base"] + f["norms"]
        O = o["own"] + [o["norm"]]
        D = list(f["dis"].values())
        k = {nm: kept(crossfit(c, y)) for nm, c in dict(BN=BN, BNO=BN + O, FN=BN + D, FNO=BN + O + D).items()}
        one = " ".join(gain(y, kept(crossfit(BN + [v], y)), k["BN"]) for v in D)
        print(f"  {lens:5s} {l:2d} | {gain(y, k['BNO'], k['BN'])} | {gain(y, k['FN'], k['BN'])} |"
              f" {gain(y, k['FNO'], k['BNO'])} | {one}")
