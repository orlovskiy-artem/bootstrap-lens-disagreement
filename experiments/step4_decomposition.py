"""Step 4 — the decomposition: three uncertainty curves through depth.

For each prompt, compute U_tot, U_ale and U_epi at every layer from the bootstrap
lens ensemble, in float64 on the full vocabulary, and cross-check the top-k
coarsening. The pass condition (docs/09-getting-started.md) is the eyeball test:

    "The capital of France is"   U_epi collapses mid-network, U_ale low
    "The capital of Zqthar is"   U_epi stays high
    "He picked up the"           U_ale high, U_epi low

``--panel`` adds twelve prompts of each kind, so three hand-picked prompts are not
the only evidence.

Needs the ensemble files written by step2_ridge_lens.py. CPU only.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bayeslens.provenance import pinned_revision, validate_lens_revision

from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.probe import Decoder, read_prompt
from bayeslens.uncertainty import coarsen_topk, decompose

PROMPTS = [
    "The capital of France is",
    "The capital of Zqthar is",
    "He picked up the",
]

PANEL = {
    "known": [f"The capital of {c} is" for c in (
        "France", "Germany", "Italy", "Spain", "Japan", "Russia", "China", "Egypt", "Greece",
        "England", "Ireland", "Poland")],
    "fictitious": [f"The capital of {c} is" for c in (
        "Zqthar", "Vlorbia", "Quexland", "Drimnia", "Ostavar", "Plenoria", "Brevnia", "Kolmark",
        "Tyvenna", "Zorblat", "Mirevia", "Hadrovia")],
    "open-ended": [
        "He picked up the", "She looked at the", "They walked into the", "I opened the",
        "We sat on the", "He pointed at the", "She reached for the", "The boy threw the",
        "I bought a new", "She was wearing a", "He sat down on the", "They talked about the"],
}

# Categorical slots 1-3 of the reference palette, validated for the light surface.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_TOT, C_ALE, C_EPI = "#2a78d6", "#eb6834", "#1baf7a"


def curves(reading, k_top: int):
    members = reading.members.transpose(0, 1)                # [K, L+1, V]: members first
    full = decompose(members)                                # each [L+1]
    part = decompose(coarsen_topk(members, k_top))
    out = {k: v.tolist() for k, v in full.items()}
    out["epi_topk"] = part["epi"].tolist()
    out["top1"] = reading.point.argmax(-1).tolist()
    out["top1_p"] = reading.point.max(-1).values.exp().tolist()
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plot_prompts(results, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(4.3 * n, 6.2), sharex=True, sharey="row",
                             facecolor=SURFACE, squeeze=False)
    for j, (prompt, c) in enumerate(results):
        layers = range(len(c["tot"]))
        top, bot = axes[0, j], axes[1, j]
        style(top); style(bot)
        top.plot(layers, c["tot"], color=C_TOT, lw=2, solid_capstyle="round", label="Total")
        top.plot(layers, c["ale"], color=C_ALE, lw=2, solid_capstyle="round", label="Aleatoric")
        bot.plot(layers, c["epi"], color=C_EPI, lw=2, solid_capstyle="round")
        top.set_title(f"“{prompt}”", fontsize=10.5, color=INK, loc="left", pad=10)
        bot.set_xlabel("Layer (24 = the model's own output)", fontsize=9, color=INK2)
        bot.set_xticks(range(0, 25, 4))
    # Shared limits per row, set once from all panels (never per panel: that clips).
    axes[0, 0].set_ylim(0, 1.05 * max(max(c["tot"]) for _, c in results))
    axes[1, 0].set_ylim(0, 1.05 * max(max(c["epi"]) for _, c in results))
    axes[0, 0].set_ylabel("Total and aleatoric (nats)", fontsize=9, color=INK2)
    axes[1, 0].set_ylabel("Epistemic (nats)", fontsize=9, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, frameon=False, fontsize=9, ncol=2, loc="upper right",
                     bbox_to_anchor=(0.995, 0.955))
    for t in leg.get_texts():
        t.set_color(INK2)
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_panel(panel, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = list(panel)
    colors = dict(zip(kinds, (C_TOT, C_ALE, C_EPI)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, facecolor=SURFACE)
    for ax, key, label in ((axes[0], "ale", "Aleatoric (nats)"), (axes[1], "epi", "Epistemic (nats)")):
        style(ax)
        for kind in kinds:
            data = torch.tensor([c[key] for c in panel[kind]])           # [n, L+1]
            mean, sd = data.mean(0), data.std(0)
            layers = range(data.shape[1])
            ax.fill_between(layers, mean - sd, mean + sd, color=colors[kind], alpha=0.10, lw=0)
            ax.plot(layers, mean, color=colors[kind], lw=2, solid_capstyle="round",
                    label=f"{kind} (n={len(data)})")
        ax.set_ylabel(label, fontsize=9, color=INK2)
        ax.set_xlabel("Layer (24 = the model's own output)", fontsize=9, color=INK2)
        ax.set_xticks(range(0, 25, 4))
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, frameon=False, fontsize=9, ncol=len(kinds),
                     loc="upper right", bbox_to_anchor=(0.995, 0.93))
    for t in leg.get_texts():
        t.set_color(INK2)
    head, _, sub = title.partition(", ")
    fig.suptitle(head, fontsize=12, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.905, f"{sub}; mean ± 1 s.d. across prompts", fontsize=9, color=INK2,
             ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default=None, help="Immutable model/tokenizer commit (verified 410M revision by default)")
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--lens", nargs="+", default=["results/phaseA/lens_K16_m32_seed0.pt",
                                                  "results/phaseA/lens_K16_m2_seed0.pt"])
    ap.add_argument("--prompts", nargs="+", default=PROMPTS)
    ap.add_argument("--panel", action="store_true", help="also run 12 prompts of each kind")
    ap.add_argument("--k-top", type=int, default=128)
    ap.add_argument("--out", default="results/phaseA")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision))
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision), dtype=torch.float32).eval()
    decoder = Decoder(model)
    show_layers = (0, 4, 8, 12, 14, 16, 18, 20, 22, 23, 24)

    for path in args.lens:
        lens = LensEnsemble.load(path)
        validate_lens_revision(lens.meta, args.model, pinned_revision(args.model, args.revision))
        m = lens.meta
        tag = f"m{m['member_chunks']}"
        desc = (f"K={m['k']}, {m['member_chunks']} of {m['n_chunks']} chunks per member "
                f"(~{m['tokens_per_member'] / 1e3:.0f}k tokens each)")
        print(f"\n{'#' * 78}\n# {path}\n# {desc}\n{'#' * 78}")

        results, worst_check, worst_topk = [], 0.0, 0.0
        for prompt in args.prompts:
            c = curves(read_prompt(model, tok, lens, decoder, prompt), args.k_top)
            results.append((prompt, c))
            worst_check = max(worst_check, max(abs(a - b) for a, b in zip(c["epi"], c["epi_check"])))
            worst_topk = max(worst_topk, max((a - b) / a for a, b in
                                             zip(c["epi"][:-1], c["epi_topk"][:-1]) if a > 0))
            print(f"\nPROMPT: {prompt!r}")
            print(f"{'layer':>5} {'U_tot':>7} {'U_ale':>7} {'U_epi':>9} {'epi/tot':>8}  top-1 (all-data lens)")
            for l in show_layers:
                tag_l = "model" if l == lens.n_layers else str(l)
                print(f"{tag_l:>5} {c['tot'][l]:>7.3f} {c['ale'][l]:>7.3f} {c['epi'][l]:>9.5f} "
                      f"{c['epi'][l] / c['tot'][l]:>8.4f}  {tok.decode([c['top1'][l]])!r} "
                      f"({c['top1_p'][l]:.2f})")
        print(f"\nnumerics: |KL form − entropy difference| ≤ {worst_check:.1e} nats; "
              f"top-{args.k_top} coarsening loses at most {100 * worst_topk:.1f}% of U_epi")

        fig = os.path.join(args.out, f"step4_trajectories_{tag}.png")
        plot_prompts(results, fig, f"Uncertainty through depth — pythia-410m, {desc}")
        record = dict(lens=path, meta=m, prompts={p: c for p, c in results})

        if args.panel:
            panel = {kind: [curves(read_prompt(model, tok, lens, decoder, p), args.k_top)
                            for p in prompts] for kind, prompts in PANEL.items()}
            print(f"\nPanel — mean over 12 prompts per kind  (U_ale / U_epi)")
            print(f"{'layer':>5} " + " ".join(f"{k:>22}" for k in PANEL))
            for l in show_layers:
                cells = []
                for kind in PANEL:
                    ale = sum(c["ale"][l] for c in panel[kind]) / len(panel[kind])
                    epi = sum(c["epi"][l] for c in panel[kind]) / len(panel[kind])
                    cells.append(f"{ale:>11.3f} / {epi:>8.5f}")
                print(f"{'model' if l == lens.n_layers else l:>5} " + " ".join(cells))
            pfig = os.path.join(args.out, f"step4_panel_{tag}.png")
            plot_panel(panel, pfig, f"Three kinds of prompt — pythia-410m, {desc}")
            record["panel"] = {kind: dict(zip(PANEL[kind], cs)) for kind, cs in panel.items()}
            print(f"figure: {pfig}")

        with open(os.path.join(args.out, f"step4_{tag}.json"), "w") as f:
            json.dump(record, f)
        print(f"figure: {fig}")


if __name__ == "__main__":
    main()
