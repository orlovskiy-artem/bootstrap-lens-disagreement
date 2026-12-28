"""Exploratory, after the Codex review of a1_utility: how the gain depends on the baseline and the target.
Own code; nothing imported from a1_utility.py."""
import itertools, json
from pathlib import Path
from purged_window_folds import purged_splits, fold_diagnostics, write_diagnostics
import numpy as np
z = np.load("results/phaseA/s0_measures.npz"); zl = np.load("results/phaseA/s0_leverage.npz")
assert np.array_equal(z["window"], zl["window"]) and np.array_equal(z["pos"], zl["pos"])
cnt = np.log1p(np.load("results/phaseA/token_counts_fit_docs.npy")[z["token"]].astype(float))
doc = z["doc"]; N = len(doc); pos = z["pos"].astype(float); ment = z["model_ent"]
docs, inv = np.unique(doc, return_inverse=True)
perm = np.random.default_rng(0).permutation(len(docs))
fold_of_doc = np.empty(len(docs), dtype=int); fold_of_doc[perm] = np.arange(len(docs)) % 5
fold = fold_of_doc[inv]
splits = purged_splits(doc, z["window"], fold)
W = np.random.default_rng(0).multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=500).astype(float)

def X(train_cols, cols):
    vs = [np.searchsorted(np.sort(t), c, side="right") / len(t) - 0.5 for t, c in zip(train_cols, cols)]
    out = [np.ones(len(cols[0]))]
    for v in vs: out += [v, v**2, v**3]
    for i, j in itertools.combinations(range(len(vs)), 2): out.append(vs[i] * vs[j])
    return np.column_stack(out)
def oof(cols, y):
    s = np.empty(N)
    for tr, te, diagnostic in splits:
        b = np.linalg.lstsq(X([c[tr] for c in cols], [c[tr] for c in cols]), y[tr], rcond=None)[0]
        s[te] = X([c[tr] for c in cols], [c[te] for c in cols]) @ b
    assert np.isfinite(s).all()
    return s
def keep(score, q=0.2):
    k = N - int(round(q * N)); m = np.zeros(N, bool); m[np.argsort(score, kind="stable")[:k]] = True; return m
def wmean(y, m):
    num = np.bincount(inv, weights=y * m, minlength=len(docs)); den = np.bincount(inv, weights=m.astype(float), minlength=len(docs))
    return num.sum() / den.sum(), (W @ num) / (W @ den)
def gain(y, mb, mf):
    (pb, bb), (pf, bf) = wmean(y, mb), wmean(y, mf)
    g = 1 - bf / bb; lo, hi = np.percentile(g, [2.5, 97.5]); return 1 - pf / pb, lo, hi
def lab(rows):
    ok = lambda t: sum(g >= t and lo > 0 for g, lo, hi in rows)
    return ("useful" if ok(0.05) >= 7 else "weak" if ok(0.02) >= 7 else "nothing") + f" ({ok(0.05)}/13 at 0.05, {ok(0.02)}/13 at 0.02)"

variants = ("A  BASE as registered", "B  U_tot in place of U_ale", "C  U_tot added to both", "D  position added to both",
            "E  target = cross-entropy, BASE as registered", "F  KL-trained flags scored on cross-entropy",
            "G  U_tot only vs U_tot + U_ale (does the split alone help?)")
rows = {v: [] for v in variants}; abs_ = {v: [] for v in variants}
for l in range(8, 21):
    ale, tot, epi = z["main_ale"][l], z["main_tot"][l], z["main_epi"][l]
    rest = [z["main_pmax"][l], zl["leverage"][l], cnt]
    dis = [epi, epi / tot, z["main_d_h"][l], z["main_d_z"][l]]
    kl = z["main_lens_kl"][l]; ce = kl + ment
    def run(v, base, full, y_fit, y_eval):
        mb, mf = keep(oof(base, y_fit)), keep(oof(full, y_fit))
        rows[v].append(gain(y_eval, mb, mf)); abs_[v].append((y_eval[mb].mean() / y_eval.mean(), y_eval[mf].mean() / y_eval.mean()))
        return mb, mf
    mbA, mfA = run(variants[0], [ale] + rest, [ale] + rest + dis, kl, kl)
    run(variants[1], [tot] + rest, [tot] + rest + dis, kl, kl)
    run(variants[2], [ale, tot] + rest, [ale, tot] + rest + dis, kl, kl)
    run(variants[3], [ale, pos] + rest, [ale, pos] + rest + dis, kl, kl)
    run(variants[4], [ale] + rest, [ale] + rest + dis, ce, ce)
    rows[variants[5]].append(gain(ce, mbA, mfA)); abs_[variants[5]].append((ce[mbA].mean() / ce.mean(), ce[mfA].mean() / ce.mean()))
    run(variants[6], [tot] + rest, [tot, ale] + rest, kl, kl)
print("gain G(0.20) of the fuller flag over the baseline, layers 8-20; * = 95% document interval above zero")
for v in variants:
    print(f"{v:<58} " + " ".join(f"{g:+.3f}{'*' if lo > 0 else ' '}" for g, lo, hi in rows[v]) + f"   {lab(rows[v])}")
print("\nshare of the target left at 20% rejection: baseline | fuller flag")
for v in variants:
    print(f"{v:<58} " + " ".join(f"{b:.2f}|{f:.2f}" for b, f in abs_[v]))
output_dir = Path("revision_results/splits")
output_dir.mkdir(parents=True, exist_ok=True)
write_diagnostics(output_dir / "a1_utility_sensitivity.folds.json", fold_diagnostics(doc, z["window"], fold))
with (output_dir / "a1_utility_sensitivity.json").open("w") as handle:
    json.dump({v: dict(gain=rows[v], left=abs_[v]) for v in variants}, handle, indent=1)
