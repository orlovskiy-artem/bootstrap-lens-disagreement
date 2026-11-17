"""Paper figures for the results that had numbers but no figure (added 2026-11-17).

Reads only saved outputs; runs no model and fits nothing. Every plotted value is checked against
the source it is drawn from, and where two sources hold the same number they are checked
against each other.

Figure 1, fig_flag_gains: the gain G(0.20) = 1 - R_full(0.2)/R_base(0.2) of three flag
comparisons on the 21,216 untouched positions of pythia-410m, layers 8 to 20, with 95%
intervals (note, §3.6 test 5; §3.7; §6 item 2):
  - the norm of the single translator's estimate over the baseline of test 3 (R-i / M-i);
  - the four disagreement measures over that baseline, without the norm (R-iii / M-iii);
  - the four measures beyond baseline plus norm (R-ii / M-ii).
  Panel a: error = KL(model || lens), from a1_norm.json (labels.R).
  Panel b: error = cross-entropy of the lens against the model's distribution, the same frozen
           flags, from a1_norm_explore2.log (the only saved form; its KL column is checked
           against a1_norm.json).
  Panel c: error = the model's own top-1 error, from a1_model_flag.json (labels).
  Dashed lines: the strong (5%) and weak (2%) gain thresholds of the registered rules.

Figure 2, fig_14b_answered: pythia-1.4b with few-shot prompts, 949 facts of eight relations,
last prompt token (note, §3.8). Partial rank correlation of each measure with being answered,
95% intervals, at layers 8, 12, 16, 20, under the primary covariates P (registered; verdict
NOTHING) and under K1 + U_ale only (secondary S1), from a4f.json. Dashed lines: |rho| = 0.10.

Outputs: results/phaseA/fig_flag_gains.{png,pdf}, results/phaseA/fig_14b_answered.{png,pdf}.
Run: .venv/bin/python experiments/paper_figures.py
"""
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = "results/phaseA"
LAYERS = list(range(8, 21))

BG, INK, MUTED, GRID = "#fcfcfa", "#222222", "#666666", "#dedcd6"
BLUE, ORANGE, TEAL = "#2a6fdb", "#e8613a", "#1b9e77"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": "#aaaaaa", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


def save(fig, stem):
    for ext, kw in (("png", {"dpi": 200}), ("pdf", {})):
        fig.savefig(os.path.join(R, f"{stem}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print("wrote", os.path.join(R, stem + ".{png,pdf}"))


def parse_explore2():
    """Rows of a1_norm_explore2.log: '  8 R-i   KL  +6.5%[ +5.3, +7.8]  CE  +0.7%[ -0.5, +1.7] ...'."""
    num = r"([+-]?\d+\.\d)"
    pat = re.compile(r"^\s*(\d+)?\s+(R-i{1,3})\s+KL\s+" + num + r"%\[\s*" + num + r",\s*" + num +
                     r"\]\s+CE\s+" + num + r"%\[\s*" + num + r",\s*" + num + r"\]")
    out, layer = {}, None
    with open(os.path.join(R, "a1_norm_explore2.log")) as f:
        for line in f:
            m = pat.match(line)
            if not m:
                continue
            if m.group(1):
                layer = int(m.group(1))
            v = [float(x) / 100 for x in m.groups()[2:]]
            out[(layer, m.group(2))] = dict(kl=v[0:3], ce=v[3:6])
    return out


FLAGS = [  # (key in the rules, legend label, colour, x offset)
    ("i", "Norm of the estimate, over the baseline", BLUE, -0.22),
    ("iii", "Ensemble's four measures, over the baseline", ORANGE, 0.0),
    ("ii", "Ensemble's four measures, beyond baseline + norm", TEAL, 0.22),
]


def fig_flag_gains():
    kl = load("a1_norm.json")["labels"]["R"]
    me = load("a1_model_flag.json")["labels"]
    ex = parse_explore2()
    assert load("a1_norm.json")["layers"] == LAYERS == load("a1_model_flag.json")["layers"]

    panels = {"a": {}, "b": {}, "c": {}}
    for k, *_ in FLAGS:
        panels["a"][k] = [tuple(g) for g in kl[f"R-{k}"]["G"]]
        panels["c"][k] = [tuple(g) for g in me[f"M-{k}"]["G"]]
        panels["b"][k] = [tuple(ex[(l, f"R-{k}")]["ce"]) for l in LAYERS]
        # The log's KL column must be the JSON's G, to the log's rounding.
        for l, g in zip(LAYERS, panels["a"][k]):
            assert all(abs(a - b) <= 0.0006 for a, b in zip(ex[(l, f"R-{k}")]["kl"], g)), (k, l)

    # The ranges the note quotes (§3.6 rows 5a-5c; §6 item 2), to the note's rounding.
    def rng(p, k):
        e = [g[0] for g in panels[p][k]]
        return round(100 * min(e), 1), round(100 * max(e), 1)
    assert rng("a", "i") == (4.3, 8.0) and rng("a", "ii") == (1.0, 2.7) and rng("a", "iii") == (5.8, 8.2)
    assert rng("c", "i") == (0.5, 1.9)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=True)
    titles = {
        "a": "a   Error: KL(model ‖ lens)",
        "b": "b   Error: cross-entropy of the lens",
        "c": "c   Error: the model's own top-1 error",
    }
    for ax, p in zip(axes, "abc"):
        ax.axhline(0, color="#aaaaaa", lw=0.8)
        for y, lab in ((0.05, "strong, 5%"), (0.02, "weak, 2%")):
            ax.axhline(y, color=MUTED, lw=0.8, ls=(0, (4, 3)))
            if p == "c":
                ax.text(14, y + 0.002, lab, va="bottom", ha="center", fontsize=7.5, color=MUTED)
        for k, label, col, dx in FLAGS:
            g = panels[p][k]
            x = [l + dx for l in LAYERS]
            ax.errorbar(x, [v[0] for v in g],
                        yerr=[[v[0] - v[1] for v in g], [v[2] - v[0] for v in g]],
                        fmt="o-", ms=3.2, lw=1.4, elinewidth=0.9, capsize=0, color=col, label=label)
        ax.set_title(titles[p], loc="left", fontsize=10)
        ax.set_xticks(range(8, 21, 2))
        ax.set_xlabel("Layer")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("Gain at 20% rejection, G(0.20)")
    axes[0].set_xlim(7.5, 20.5)
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.06,
             "pythia-410m, ridge lens, 21,216 positions from documents nothing had read; risk models "
             "fitted on earlier positions and frozen. Baseline: the single translator's entropy, top "
             "probability and margin, leverage, token rarity. Bars: 95% intervals.",
             ha="center", fontsize=7.5, color=MUTED, wrap=True)
    fig.tight_layout()
    save(fig, "fig_flag_gains")


MEASURES = [("U_epi", "U_epi"), ("U_epi/U_tot", "U_epi / U_tot"), ("D_h", "D_h"),
            ("D_z", "D_z"), ("raw_spread", "raw spread")]
L14 = [8, 12, 16, 20]


def fig_14b_answered():
    d = load("a4f.json")
    assert d["layers"] == L14
    prim = d["results"]["primary"]["rho"]
    s1 = d["results"]["secondary"]["S1"]["rho"]
    # Spot checks against the table of §3.8.
    assert round(prim["U_epi"]["16"][0], 2) == -0.13 and round(prim["D_h"]["16"][0], 2) == 0.09
    assert round(prim["raw_spread"]["16"][0], 2) == 0.07 and round(prim["D_z"]["8"][0], 2) == 0.07
    dh = [s1["D_h"][str(l)][0] for l in L14]
    assert round(min(dh), 2) == 0.16 and round(max(dh), 2) == 0.29

    fig, axes = plt.subplots(1, 5, figsize=(12.5, 3.3), sharey=True)
    for ax, (key, name) in zip(axes, MEASURES):
        ax.axhline(0, color="#aaaaaa", lw=0.8)
        for y in (0.10, -0.10):
            ax.axhline(y, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        for src, label, col, dx in ((s1, "K1 + U_ale only (secondary S1)", ORANGE, -0.6),
                                    (prim, "Primary covariates P (registered)", BLUE, 0.6)):
            v = [src[key][str(l)] for l in L14]
            ax.errorbar([l + dx for l in L14], [x[0] for x in v],
                        yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]],
                        fmt="o-", ms=3.5, lw=1.4, elinewidth=1.0, capsize=0, color=col, label=label)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xticks(L14)
        ax.set_xlabel("Layer")
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("Partial rank correlation\nwith being answered")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.09))
    fig.text(0.5, -0.08,
             "pythia-1.4b, four demonstrations per relation; 949 facts of eight relations (282 "
             "answered), last prompt token, ranks within relation. P = K1 (subject length), the "
             "model's output entropy and top probability, U_ale, leverage, the estimate norm. "
             "Dashed: |rho| = 0.10. Bars: 95% intervals over facts.",
             ha="center", fontsize=7.5, color=MUTED, wrap=True)
    fig.tight_layout()
    save(fig, "fig_14b_answered")


if __name__ == "__main__":
    fig_flag_gains()
    fig_14b_answered()
