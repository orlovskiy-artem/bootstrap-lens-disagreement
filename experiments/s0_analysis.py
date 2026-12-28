"""S0 / gate G1, analysis — applies the reading fixed in s0_measure.py before the run.

    G1a  degeneracy      Spearman ρ(U_epi, U_ale) per layer            (fail ≥ 0.9, target < 0.7)
    G1b  rank stability  Spearman of U_epi between the two ensembles   (pass > 0.8)
    A′   beyond entropy  partial Spearman of each measure with
                           T1  the model's own next-token loss
                           T2  the lens's reading error KL(model ‖ lens)
                         given U_ale at that layer (50 quantile bins)

"Partial Spearman given C": rank both variables over all positions, subtract the
mean rank within each quantile bin of C, correlate what is left.

Intervals are 95% percentile intervals over 500 resamples of *documents* (tokens
from one document are not independent). Ranks and bins are held fixed across
resamples, which is an approximation; with hundreds of documents it is a mild one.

Not pre-registered, reported as secondary: T1 with the model's own output entropy
held fixed as well (10 x 10 bins).

Exploratory, added after the first look at the results (2026-11-10) to say what
the disagreement does track: its correlation with the model's own output entropy,
T2 with that entropy held fixed too, and its correlation with how often the
current token occurs in the documents the lens was fitted on.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata

INTEREST = range(8, 21)
MEASURES = ("U_epi", "U_epi/U_tot", "D_h", "D_z")
SURVIVE, WEAK = 0.10, 0.05

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_LINE = "#2a78d6"


def measures(z, prefix, layer, index=None):
    get = lambda k: z[f"{prefix}_{k}"][layer] if index is None else z[f"{prefix}_{k}"][layer][index]
    epi, tot = get("epi"), get("tot")
    return {"U_epi": epi, "U_epi/U_tot": epi / tot, "D_h": get("d_h"), "D_z": get("d_z")}


def qbins(x, n_bins):
    """Quantile-bin index of every element (equal-count bins)."""
    order = rankdata(x, method="ordinal").astype(np.int64) - 1
    return np.minimum(order * n_bins // len(x), n_bins - 1)


def demean(x, cell):
    sums = np.bincount(cell, weights=x)
    return x - (sums / np.maximum(np.bincount(cell), 1))[cell]


class DocBootstrap:
    """Correlations with percentile intervals over resampled documents."""

    def __init__(self, doc, n_boot=500, seed=0):
        _, self.inv = np.unique(doc, return_inverse=True)
        self.n_docs = int(self.inv.max()) + 1
        rng = np.random.default_rng(seed)
        self.counts = rng.multinomial(self.n_docs, np.full(self.n_docs, 1 / self.n_docs),
                                      size=n_boot).astype(np.float64)        # [B, docs]

    @staticmethod
    def _r(s):
        n, sa, sb, saa, sbb, sab = np.moveaxis(s, -1, 0)
        return (sab - sa * sb / n) / np.sqrt((saa - sa * sa / n) * (sbb - sb * sb / n))

    def corr(self, a, b, index=None):
        inv = self.inv if index is None else self.inv[index]
        cols = (np.ones_like(a), a, b, a * a, b * b, a * b)
        per_doc = np.stack([np.bincount(inv, weights=c, minlength=self.n_docs) for c in cols], 1)
        lo, hi = np.percentile(self._r(self.counts @ per_doc), [2.5, 97.5])
        return [float(self._r(per_doc.sum(0))), float(lo), float(hi)]

    def spearman(self, a, b, index=None):
        return self.corr(rankdata(a), rankdata(b), index)

    def partial(self, a, b, cell, index=None):
        return self.corr(demean(rankdata(a), cell), demean(rankdata(b), cell), index)


def token_counts(cfg, cache):
    """Occurrences of every token in the documents the lens was fitted on."""
    if os.path.exists(cache):
        return np.load(cache)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from bayeslens.corpus import HELDOUT_DOCS, doc_order

    meta = cfg["main_meta"]
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=meta["revision"])
    texts = load_dataset(cfg["dataset"], split="train")["text"]
    order = doc_order(len(texts), seed=meta.get("doc_order_seed", 0))
    docs = [texts[i] for i in order[:-HELDOUT_DOCS]][: meta["docs_used"]]
    counts = np.zeros(len(tok) + 1024, dtype=np.int64)
    for start in range(0, len(docs), 64):
        for ids in tok(docs[start : start + 64], add_special_tokens=False)["input_ids"]:
            counts += np.bincount(ids[:8192], minlength=len(counts))
    np.save(cache, counts)
    return counts


def reading(rows):
    """Apply the pre-registered rule to [(rho, lo, hi)] at the layers of interest."""
    hit = lambda thr: sum(abs(r) >= thr and (lo > 0 or hi < 0) for r, lo, hi in rows)
    need = (len(rows) + 1) // 2
    label = "survives" if hit(SURVIVE) >= need else "weak" if hit(WEAK) >= need else "nothing"
    return dict(reading=label, layers_at_0_10=hit(SURVIVE), layers_at_0_05=hit(WEAK),
                layers=len(rows), median=float(np.median([r for r, _, _ in rows])),
                positive=sum(r > 0 for r, _, _ in rows))


def fmt(c, star=True):
    mark = "*" if star and (c[1] > 0 or c[2] < 0) else " "
    return f"{c[0]:+.2f}{mark}"


def plot(res, layers, path, title, subtitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = (("vs_ale", "Rank correlation\nwith entropy"),
            ("t1", "With the model's loss,\nentropy held fixed"),
            ("t2", "With the lens's reading\nerror, entropy held fixed"))
    names = {"U_epi": "U_epi (nats)", "U_epi/U_tot": "U_epi / U_tot",
             "D_h": "D_h (spread of the state estimate)", "D_z": "D_z (spread of the logits)"}
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 8.2), sharex=True, sharey="row",
                             facecolor=SURFACE)
    lo_i, hi_i = min(INTEREST), max(INTEREST)
    for i, (key, ylabel) in enumerate(rows):
        vals = np.array([[res[key][m][str(l)] for l in layers] for m in MEASURES])   # [4, L, 3]
        pad = 0.06
        ymin = min(vals[..., 1].min() - pad, -0.16 if i else -0.05)
        ymax = max(vals[..., 2].max() + pad, 0.16 if i else 1.0)
        for j, m in enumerate(MEASURES):
            ax = axes[i, j]
            ax.set_facecolor(SURFACE)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=MUTED, labelsize=9, length=0)
            ax.grid(axis="y", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            ax.axvspan(lo_i, hi_i, color=GRID, alpha=0.35, lw=0)
            ax.axhline(0, color=AXIS, lw=1)
            if i:
                for y in (-SURVIVE, SURVIVE):
                    ax.axhline(y, color=MUTED, lw=1, ls=(0, (3, 3)))
            elif j == 0:
                for y, text in ((0.9, "stop at 0.9"), (0.7, "target below 0.7")):
                    ax.axhline(y, color=MUTED, lw=1, ls=(0, (3, 3)))
                    ax.text(layers[0], y + 0.015, text, fontsize=8, color=INK2, va="bottom")
            v = vals[j]
            ax.fill_between(layers, v[:, 1], v[:, 2], color=C_LINE, alpha=0.18, lw=0)
            ax.plot(layers, v[:, 0], color=C_LINE, lw=2, solid_capstyle="round")
            ax.set_ylim(ymin, ymax)
            ax.set_xticks(range(0, 24, 4))
            if i == 0:
                ax.set_title(names[m], fontsize=10.5, color=INK, loc="left", pad=8)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9, color=INK2)
            if i == 2:
                ax.set_xlabel("Layer", fontsize=9, color=INK2)
    axes[1, 0].text(layers[0], SURVIVE + 0.012, "±0.10: counts as surviving", fontsize=8,
                    color=INK2, va="bottom")
    axes[0, 3].text(hi_i, axes[0, 3].get_ylim()[0] + 0.03, "layers of interest ", fontsize=8,
                    color=INK2, ha="right", va="bottom")
    fig.suptitle(title, fontsize=12.5, color=INK, x=0.012, ha="left")
    fig.text(0.012, 0.935, subtitle, fontsize=9, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", default="results/phaseA/s0_measures.npz")
    ap.add_argument("--out", default="results/phaseA")
    ap.add_argument("--name", default="s0")
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args()

    z = np.load(args.measures)
    cfg = json.loads(str(z["config"]))
    layers = [int(l) for l in z["layers"]]
    interest = [l for l in layers if l in INTEREST]
    doc, alt_index = z["doc"], z["alt_index"]
    n, n_docs = len(doc), len(np.unique(doc))
    boot = DocBootstrap(doc, args.boot)
    t1 = z["model_nll"]
    model_ent = z["model_ent"]

    counts = token_counts(cfg, os.path.join(args.out, "token_counts_fit_docs.npy"))
    log_freq = np.log1p(counts[z["token"]])
    cell_freq = qbins(log_freq, args.bins)

    res = {k: {m: {} for m in MEASURES} for k in (
        "vs_ale", "pearson", "stability", "t1", "t2", "t1_raw", "t2_raw", "t1_also_model_entropy",
        "x_model_entropy", "x_model_entropy_given_ale", "x_t2_also_model_entropy", "x_token_freq",
        "x_model_entropy_given_token_freq")}
    res.update(entropy_t1={}, entropy_t2={}, split_half={}, epi_share={}, lens_top1={})
    for l in layers:
        ms, ale = measures(z, "main", l), z["main_ale"][l]
        ms_alt = measures(z, "alt", l)
        t2 = z["main_lens_kl"][l]
        cell = qbins(ale, args.bins)
        cell2 = np.zeros(n, dtype=np.int64)                      # 10 bins of model entropy
        for c in range(10):                                      # inside each decile of U_ale
            inside = qbins(ale, 10) == c
            cell2[inside] = c * 10 + qbins(model_ent[inside], 10)
        s = str(l)
        for m in MEASURES:
            res["vs_ale"][m][s] = boot.spearman(ms[m], ale)
            res["pearson"][m][s] = boot.corr(ms[m], ale)
            res["stability"][m][s] = boot.spearman(ms[m][alt_index], ms_alt[m], alt_index)
            res["t1"][m][s] = boot.partial(ms[m], t1, cell)
            res["t2"][m][s] = boot.partial(ms[m], t2, cell)
            res["t1_raw"][m][s] = boot.spearman(ms[m], t1)
            res["t2_raw"][m][s] = boot.spearman(ms[m], t2)
            res["t1_also_model_entropy"][m][s] = boot.partial(ms[m], t1, cell2)
            res["x_model_entropy"][m][s] = boot.spearman(ms[m], model_ent)
            res["x_model_entropy_given_ale"][m][s] = boot.partial(ms[m], model_ent, cell)
            res["x_t2_also_model_entropy"][m][s] = boot.partial(ms[m], t2, cell2)
            res["x_token_freq"][m][s] = boot.spearman(ms[m], log_freq)
            res["x_model_entropy_given_token_freq"][m][s] = boot.partial(ms[m], model_ent, cell_freq)
        res["entropy_t1"][s] = boot.spearman(ale, t1)
        res["entropy_t2"][s] = boot.spearman(ale, t2)
        res["split_half"][s] = boot.spearman(z["main_epi_a"][l], z["main_epi_b"][l])
        res["epi_share"][s] = float(np.median(ms["U_epi/U_tot"]))
        res["lens_top1"][s] = float(z["main_top1_match"][l].mean())

    mm, am = cfg["main_meta"], cfg["alt_meta"]
    print(f"S0 on {n} held-out positions from {n_docs} documents ({cfg['model']})")
    print(f"main ensemble: K={mm['k']}, {mm['member_chunks']} of {mm['n_chunks']} chunks per member; "
          f"alternative: {am['member_chunks']} of {am['n_chunks']} (read at {len(alt_index)} positions)")
    print(f"model: perplexity {np.exp(t1.mean()):.2f}, top-1 accuracy {z['model_ok'].mean():.3f}; "
          f"mean loss {t1.mean():.3f} vs mean output entropy {model_ent.mean():.3f} nats; "
          f"Spearman(loss, output entropy) {boot.spearman(t1, model_ent)[0]:+.2f}")
    print("* = 95% document-bootstrap interval excludes zero\n")

    head = " ".join(f"{m:>12}" for m in MEASURES)
    print("G1a — Spearman correlation with U_ale across positions")
    print(f"{'layer':>5} {head}   {'U_epi 95% interval':>20} {'Pearson U_epi':>14} {'median U_epi/U_tot':>19}")
    for l in layers:
        s = str(l)
        c = res["vs_ale"]["U_epi"][s]
        print(f"{l:>5} " + " ".join(f"{res['vs_ale'][m][s][0]:>+12.2f}" for m in MEASURES)
              + f"   {f'[{c[1]:+.2f}, {c[2]:+.2f}]':>20} {res['pearson']['U_epi'][s][0]:>+14.2f} "
              f"{res['epi_share'][s]:>19.5f}")

    print("\nG1b — rank stability: Spearman between the two ensembles; split-half of the main one")
    print(f"{'layer':>5} {head} {'split-half U_epi':>17}")
    for l in layers:
        s = str(l)
        print(f"{l:>5} " + " ".join(f"{res['stability'][m][s][0]:>+12.2f}" for m in MEASURES)
              + f" {res['split_half'][s][0]:>+17.2f}")

    for key, ent, name in (("t1", "entropy_t1", "T1, the model's own next-token loss"),
                           ("t2", "entropy_t2", "T2, the lens's reading error KL(model ‖ lens)")):
        print(f"\nA′ — partial Spearman with {name}, given U_ale")
        print(f"{'layer':>5} {'U_ale alone':>12} {head}")
        for l in layers:
            s = str(l)
            print(f"{l:>5} {fmt(res[ent][s]):>12} "
                  + " ".join(f"{fmt(res[key][m][s]):>12}" for m in MEASURES))

    print("\nSecondary (not pre-registered) — T1, given U_ale and the model's own output entropy")
    print(f"{'layer':>5} {head}")
    for l in layers:
        print(f"{l:>5} " + " ".join(f"{fmt(res['t1_also_model_entropy'][m][str(l)]):>12}"
                                    for m in MEASURES))

    print("\nEXPLORATORY — added after the first look at the results; not pre-registered")
    for title, left, right in (
        ("Spearman with the model's own output entropy:  raw  |  given U_ale",
         "x_model_entropy", "x_model_entropy_given_ale"),
        ("T2 given U_ale and the model's output entropy  |  model's output entropy given the "
         "current token's frequency", "x_t2_also_model_entropy", "x_model_entropy_given_token_freq"),
        ("Spearman with log frequency of the current token (raw)", "x_token_freq", None)):
        print(f"\n{title}")
        print(f"{'layer':>5} {head}" + (f"  | {head}" if right else ""))
        for l in layers:
            row = " ".join(f"{fmt(res[left][m][str(l)]):>12}" for m in MEASURES)
            if right:
                row += "  | " + " ".join(f"{fmt(res[right][m][str(l)]):>12}" for m in MEASURES)
            print(f"{l:>5} {row}")

    # ---- the pre-registered reading -----------------------------------------
    at = lambda table: [tuple(table[str(l)]) for l in interest]
    g1a = [res["vs_ale"]["U_epi"][str(l)][0] for l in interest]
    g1b = [res["stability"]["U_epi"][str(l)][0] for l in interest]
    verdict = dict(
        layers_of_interest=interest,
        g1a=dict(min=min(g1a), max=max(g1a), layers_at_or_above_0_9=sum(r >= 0.9 for r in g1a),
                 layers_below_0_7=sum(r < 0.7 for r in g1a),
                 passed=bool(max(g1a) < 0.9), target_met=bool(max(g1a) < 0.7)),
        g1b=dict(min=min(g1b), max=max(g1b), passed=bool(min(g1b) > 0.8)),
        t1={m: reading(at(res["t1"][m])) for m in MEASURES},
        t2={m: reading(at(res["t2"][m])) for m in MEASURES},
        t1_also_model_entropy={m: reading(at(res["t1_also_model_entropy"][m])) for m in MEASURES})
    print(f"\nPre-registered reading, layers {interest[0]}-{interest[-1]} ({len(interest)} layers)")
    a, b = verdict["g1a"], verdict["g1b"]
    print(f"  G1a  ρ(U_epi, U_ale) ranges {a['min']:+.2f} to {a['max']:+.2f}: "
          f"{'PASS' if a['passed'] else 'FAIL'} (< 0.9 everywhere); target < 0.7 "
          f"{'met' if a['target_met'] else 'not met'} ({a['layers_below_0_7']} of {len(interest)} layers)")
    print(f"  G1b  U_epi rank stability across ensembles ranges {b['min']:+.2f} to {b['max']:+.2f}: "
          f"{'PASS' if b['passed'] else 'FAIL'} (> 0.8 everywhere)")
    for key, name in (("t1", "T1 model loss"), ("t2", "T2 lens reading error"),
                      ("t1_also_model_entropy", "T1, model entropy also fixed (secondary)")):
        print(f"  A′   {name}")
        for m in MEASURES:
            v = verdict[key][m]
            print(f"         {m:<12} {v['reading']:<9} median {v['median']:+.3f}; |ρ| ≥ 0.10 and "
                  f"nonzero at {v['layers_at_0_10']}/{v['layers']} layers, ≥ 0.05 at "
                  f"{v['layers_at_0_05']}/{v['layers']}; positive at {v['positive']}/{v['layers']}")

    with open(os.path.join(args.out, f"{args.name}_summary.json"), "w") as f:
        json.dump(dict(config=cfg, n=n, n_docs=n_docs, bins=args.bins, boot=args.boot,
                       results=res, verdict=verdict), f, indent=1)
    fig = os.path.join(args.out, f"{args.name}_summary.png")
    plot(res, layers, fig, f"Is lens disagreement more than entropy? — {cfg['model'].split('/')[-1]}",
         f"{n:,} held-out positions from {n_docs} documents; K={mm['k']} ordinary bootstrap; "
         f"shaded band = 95% interval over resampled documents")
    print(f"\nfigure: {fig}")


if __name__ == "__main__":
    main()
