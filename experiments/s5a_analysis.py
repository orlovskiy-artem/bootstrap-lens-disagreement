"""S5a, analysis — applies the reading fixed in s5a_measure.py before the run.

    told    "<statement of this fact> <prompt>"
    other   "<statement of another fact of the same relation> <prompt>"
    alone   "<prompt>"                                  (from S1)

    R1  paired, nothing held fixed: matched-pairs rank-biserial correlation of
        (told - other); -1 if every fact is lower when told, +1 if every fact is higher
    R2  the two conditions pooled; within-relation Spearman of the measure with
        told (1) against other (0), given a cubic polynomial of the within-relation
        rank of U_ale at the same layer and position
    R3  dose: across facts, within-relation Spearman of (told - other) in the measure
        with (told - other) in log p(object's first token), given (told - other) in U_ale

Intervals are 95% percentile intervals over 1000 resamples of facts drawn inside
each relation, with the ranks held fixed (as in S0 and S1). A fact's two rows are
always resampled together.

Secondary, declared before the run: R2 with leverage also held fixed (R2+lev), R2
with the model's own output entropy also held fixed (R2+ent), the subject
position, the pairs whose two prompts have the same number of tokens, and ``other``
against ``alone``.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata

from s1_analysis import (AXIS, C_CTRL, C_RAW, EPI_MEASURES, GRID, INK, INK2, INTEREST, MEASURES,
                         MUTED, POSITIONS, SURFACE, TRACK, WEAK, FactBootstrap, no_nan, rank_within)

CONTROLS = ("R2", "R2+lev", "R2+ent")


class PooledBootstrap(FactBootstrap):
    """FactBootstrap over stacked [condition A; condition B] vectors of length 2n."""

    def __init__(self, rel, mask, n_boot=1000, seed=0):
        super().__init__(rel, mask, n_boot, seed)
        self.facts = self.idx
        self.idx = np.concatenate([self.idx, self.idx + len(rel)])
        self.w = np.concatenate([self.w, self.w], axis=1)

    def rank_biserial(self, d):
        """[r, lo, hi] for paired differences ``d`` (one per fact)."""
        d = d[self.facts]
        rk = rankdata(np.abs(d))
        s = np.sign(d) * rk
        w = self.w[:, : len(d)]
        lo, hi = np.percentile((w @ s) / (w @ rk), [2.5, 97.5])
        return [float(s.sum() / rk.sum()), float(lo), float(hi)]


def cubic(u):
    return [u, u ** 2, u ** 3]


def label(rows):
    """The pre-registered label for [(stat, lo, hi)] at the layers of interest."""
    need = (len(rows) + 1) // 2
    neg = lambda thr: sum(r <= -thr and hi < 0 for r, lo, hi in rows)
    pos = lambda thr: sum(r >= thr and lo > 0 for r, lo, hi in rows)
    name = ("falls" if neg(TRACK) >= need else "rises" if pos(TRACK) >= need
            else "weakly falls" if neg(WEAK) >= need else "weakly rises" if pos(WEAK) >= need
            else "nothing")
    val = [r for r, _, _ in rows]
    return dict(reading=name, median=float(np.median(val)), min=float(min(val)),
                max=float(max(val)), neg_at_0_10=neg(TRACK), pos_at_0_10=pos(TRACK),
                neg_at_0_05=neg(WEAK), pos_at_0_05=pos(WEAK), layers=len(rows))


def contrast(a, b, rel, mask, layers, n_boot, ent=None):
    """Every statistic for condition ``a`` (coded 1) against ``b`` (coded 0) at one position.

    ``a`` and ``b`` map a key (tot, ale, epi, d_h, d_z, leverage) to [layers, n]; ``ent``
    is the pair of per-fact model output entropies, or None.
    """
    n = len(rel)
    rel2, mask2 = np.tile(rel, 2), np.tile(mask, 2)
    boot = PooledBootstrap(rel, mask, n_boot)
    rs2 = lambda x, y: rank_within(np.concatenate([x, y]).astype(np.float64), rel2, mask2)
    cond = rs2(np.ones(n), np.zeros(n))
    ent2 = None if ent is None else rs2(*ent)
    get = lambda z, l: {"U_ale": z["ale"][l], "U_epi": z["epi"][l], "U_epi/U_tot": z["epi"][l] / z["tot"][l],
                        "D_h": z["d_h"][l], "D_z": z["d_z"][l]}
    out = {k: {m: {} for m in MEASURES} for k in ("R1",) + CONTROLS}
    for l in layers:
        ma, mb = get(a, l), get(b, l)
        ale2, lev2 = rs2(ma["U_ale"], mb["U_ale"]), rs2(a["leverage"][l], b["leverage"][l])
        covs = {"R2": cubic(ale2), "R2+lev": cubic(ale2) + cubic(lev2)}
        if ent2 is not None:
            covs["R2+ent"] = cubic(ale2) + cubic(ent2)
        for m in MEASURES:
            out["R1"][m][str(l)] = boot.rank_biserial(ma[m] - mb[m])
            if m == "U_ale":
                continue
            for c, cv in covs.items():
                out[c][m][str(l)] = boot.partial(rs2(ma[m], mb[m]), cond, cv)
    return out


def plot(res, layers, path, title, subtitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"U_ale": "U_ale (entropy)", "U_epi": "U_epi (nats)", "U_epi/U_tot": "U_epi / U_tot",
             "D_h": "D_h (spread of the state estimate)", "D_z": "D_z (spread of the logits)"}
    rows = (("final", "Read at the last prompt token\n(where the object is predicted)"),
            ("subject", "Read at the last\nsubject token"))
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.6), sharex=True, sharey=True, facecolor=SURFACE)
    lo_i, hi_i = min(INTEREST), max(INTEREST)
    get = lambda pos, key, m: np.array([res[pos][key][m][str(l)] for l in layers])
    for i, (pos, ylabel) in enumerate(rows):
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
            for y in (-TRACK, TRACK):
                ax.axhline(y, color=MUTED, lw=1, ls=(0, (3, 3)))
            raw = get(pos, "R1", m)
            ax.plot(layers, raw[:, 0], color=C_RAW, lw=2, solid_capstyle="round")
            if m != "U_ale":
                ctrl = get(pos, "R2", m)
                ax.fill_between(layers, ctrl[:, 1], ctrl[:, 2], color=C_CTRL, alpha=0.18, lw=0)
                ax.plot(layers, ctrl[:, 0], color=C_CTRL, lw=2, solid_capstyle="round")
            ax.set_ylim(-1.04, 1.04)
            ax.set_xticks(range(0, 24, 4))
            if i == 0:
                ax.set_title(names[m], fontsize=10.5, color=INK, loc="left", pad=8)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9, color=INK2)
            if i == 1:
                ax.set_xlabel("Layer", fontsize=9, color=INK2)
    axes[0, 4].text(hi_i, -1.0, "layers of interest ", fontsize=8, color=INK2, ha="right", va="bottom")
    handles = [plt.Line2D([], [], color=C_RAW, lw=2, label="Nothing held fixed (paired)"),
               plt.Line2D([], [], color=C_CTRL, lw=2, label="Lens entropy held fixed (band: 95% interval)")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.955), ncol=2,
               frameon=False, fontsize=9, labelcolor=INK2, handlelength=1.6)
    fig.suptitle(title, fontsize=12.5, color=INK, x=0.012, ha="left")
    fig.text(0.012, 0.925, subtitle, fontsize=9, color=INK2, ha="left")
    fig.text(0.012, 0.893, "Below zero: lower when the model is told the fact than after a sentence "
             "about another subject. Dashed lines: ±0.10, the threshold fixed in advance. The "
             "epistemic reading predicts blue below −0.10.", fontsize=9, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="results/phaseA/s1_facts.json")
    ap.add_argument("--measures", default="results/phaseA/s5a_measures.npz")
    ap.add_argument("--alone", default="results/phaseA/s1_measures.npz")
    ap.add_argument("--out", default="results/phaseA")
    ap.add_argument("--name", default="s5a")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    spec = json.load(open(args.facts))
    z, z1 = np.load(args.measures), np.load(args.alone)
    cfg = json.loads(str(z["config"]))
    assert np.array_equal(z["ids"], z1["ids"]), "S1 and S5a are not on the same facts"
    by_id = {f["id"]: f for f in spec["facts"]}
    props = list(spec["templates"])
    rel = np.array([props.index(by_id[int(i)]["prop"]) for i in z["ids"]])
    n = len(rel)
    layers = list(range(z["epi"].shape[2]))
    interest = [l for l in layers if l in INTEREST]
    keys = ("tot", "ale", "epi", "d_h", "d_z", "leverage")
    same_len = z["n_prompt_tok"][0] == z["n_prompt_tok"][1]
    at = lambda table: [tuple(table[str(l)]) for l in interest]

    res, used, sub, vs_alone, dose = {}, {}, {}, {}, {}
    for pi, pos in enumerate(POSITIONS):
        told = {k: z[k][0, pi] for k in keys}
        other = {k: z[k][1, pi] for k in keys}
        alone = {k: z1[k][pi] for k in keys}
        mask = (z[f"sink_{pos}"][0] == 0) & (z[f"sink_{pos}"][1] == 0)
        used[pos] = int(mask.sum())
        ent = (z["model_ent"][0], z["model_ent"][1])
        res[pos] = contrast(told, other, rel, mask, layers, args.boot, ent)
        sub[pos] = contrast(told, other, rel, mask & same_len, interest, args.boot, ent)
        vs_alone[pos] = contrast(other, alone, rel, mask & (z1[f"sink_{pos}"] == 0), interest,
                                 args.boot, (z["model_ent"][1], z1["model_ent"]))
        boot = FactBootstrap(rel, mask, args.boot)                       # R3, across facts
        rs = lambda x: rank_within(np.asarray(x, dtype=np.float64), rel, mask)
        gain = rs(z["logp_obj"][0] - z["logp_obj"][1])
        dose[pos] = {m: {} for m in EPI_MEASURES}
        for l in interest:
            d = {"U_epi": told["epi"][l] - other["epi"][l],
                 "U_epi/U_tot": told["epi"][l] / told["tot"][l] - other["epi"][l] / other["tot"][l],
                 "D_h": told["d_h"][l] - other["d_h"][l], "D_z": told["d_z"][l] - other["d_z"][l]}
            d_ale = rs(told["ale"][l] - other["ale"][l])
            for m in EPI_MEASURES:
                dose[pos][m][str(l)] = boot.partial(rs(d[m]), gain, [d_ale])

    # ---- the Check ---------------------------------------------------------------
    everyone = PooledBootstrap(rel, np.ones(n, dtype=bool), args.boot)
    gain_r1 = everyone.rank_biserial(z["logp_obj"][0] - z["logp_obj"][1])
    ent_r1 = everyone.rank_biserial(z["model_ent"][0] - z["model_ent"][1])
    acc = dict(told=float(z["correct"][0].mean()), other=float(z["correct"][1].mean()),
               alone=float(z1["correct"].mean()))
    check = dict(accuracy=acc, logp_gain_r1=gain_r1, model_entropy_r1=ent_r1,
                 median_logp_obj=dict(told=float(np.median(z["logp_obj"][0])),
                                      other=float(np.median(z["logp_obj"][1])),
                                      alone=float(np.median(z1["logp_obj"]))),
                 median_model_ent=dict(told=float(np.median(z["model_ent"][0])),
                                       other=float(np.median(z["model_ent"][1])),
                                       alone=float(np.median(z1["model_ent"]))),
                 holds=bool(acc["told"] >= 0.5 and gain_r1[0] >= 0.5 and gain_r1[1] > 0))

    # ---- the pre-registered reading -----------------------------------------------
    read = lambda table, ctrl: {m: label(at(table[ctrl][m])) for m in (MEASURES if ctrl == "R1" else EPI_MEASURES)}
    verdict = {pos: {c: read(res[pos], c) for c in ("R1",) + CONTROLS} for pos in POSITIONS}
    r2 = verdict["final"]["R2"]
    falls = sum(r2[m]["reading"] == "falls" for m in EPI_MEASURES)
    rises = sum(r2[m]["reading"] == "rises" for m in EPI_MEASURES)
    outcome = ("SUPPORTED" if check["holds"] and falls >= 3 else
               "REVERSED" if check["holds"] and rises >= 3 else "NEITHER")

    lm = cfg["lens_meta"]
    print(f"S5a on {n} facts, {len(props)} relations ({cfg['model']}); lens K={lm['k']}; "
          f"layers of interest {interest[0]}-{interest[-1]}")
    print(f"used: final position {used['final']}, subject position {used['subject']}; the two "
          f"prompts have the same number of tokens for {int(same_len.sum())} facts "
          f"({100 * same_len.mean():.1f}%)")
    print("* = 95% interval excludes zero\n")
    print("Check — does the model use the statement?")
    print(f"  continuation contains an accepted answer: told {100 * acc['told']:.1f}%, after another "
          f"fact {100 * acc['other']:.1f}%, alone {100 * acc['alone']:.1f}%")
    mo, me = check["median_logp_obj"], check["median_model_ent"]
    print(f"  median log p(object's first token): told {mo['told']:+.2f}, other {mo['other']:+.2f}, "
          f"alone {mo['alone']:+.2f};  R1 = {gain_r1[0]:+.2f} [{gain_r1[1]:+.2f}, {gain_r1[2]:+.2f}]")
    print(f"  median output entropy of the model: told {me['told']:.2f}, other {me['other']:.2f}, "
          f"alone {me['alone']:.2f} nats;  R1 = {ent_r1[0]:+.2f} [{ent_r1[1]:+.2f}, {ent_r1[2]:+.2f}]")
    print(f"  Check {'HOLDS' if check['holds'] else 'FAILS'} (told ≥ 50% and R1 of log p ≥ +0.5)\n")

    star = lambda c: f"{c[0]:+.2f}{'*' if c[1] > 0 or c[2] < 0 else ' '}"
    for pos in POSITIONS:
        for ctrl, title in (("R1", "R1 — paired, nothing held fixed (rank-biserial of told − other)"),
                            ("R2", "R2 — lens entropy held fixed (partial ρ with told)")):
            ms = MEASURES if ctrl == "R1" else EPI_MEASURES
            print(f"{pos} position — {title}")
            print(f"{'layer':>5} " + " ".join(f"{m:>12}" for m in ms))
            for l in layers:
                print(f"{l:>5} " + " ".join(f"{star(res[pos][ctrl][m][str(l)]):>12}" for m in ms))
            print()

    def lines(table, ctrls, ms=EPI_MEASURES, indent="    "):
        for c in ctrls:
            for m in ms:
                if m not in table[c]:
                    continue
                v = table[c][m]
                print(f"{indent}{c:<7} {m:<12} {v['reading']:<13} median {v['median']:+.2f} "
                      f"[{v['min']:+.2f}, {v['max']:+.2f}]; ≤ −0.10 at {v['neg_at_0_10']}/{v['layers']}, "
                      f"≥ +0.10 at {v['pos_at_0_10']}/{v['layers']}")

    print(f"Pre-registered reading, layers {interest[0]}-{interest[-1]} ({len(interest)} layers)")
    for pos in POSITIONS:
        print(f"  {pos} position{' (primary)' if pos == 'final' else ' (secondary)'}")
        lines(verdict[pos], ("R1",), MEASURES)
        lines(verdict[pos], CONTROLS)
    print(f"\n  VERDICT at the final position: {outcome} — under R2, {falls} of 4 measures fall and "
          f"{rises} rise; Check {'holds' if check['holds'] else 'fails'}")

    summ = lambda table: {c: {m: label(at(table[c][m])) for m in table[c] if table[c][m]} for c in table}
    sub_v = {pos: summ(sub[pos]) for pos in POSITIONS}
    alone_v = {pos: summ(vs_alone[pos]) for pos in POSITIONS}
    dose_v = {pos: {m: label(at(dose[pos][m])) for m in EPI_MEASURES} for pos in POSITIONS}
    print("\nSecondary")
    print(f"  pairs of equal length only ({int((same_len).sum())} facts), final position")
    lines(sub_v["final"], ("R1",), MEASURES)
    lines(sub_v["final"], ("R2",))
    print("  after another fact against alone, final position (what a sentence of the same form does)")
    lines(alone_v["final"], ("R1",), MEASURES)
    lines(alone_v["final"], ("R2",))
    print("  R3 — dose: (told − other) in the measure against the gain in log p(object), given "
          "(told − other) in U_ale")
    for pos in POSITIONS:
        for m in EPI_MEASURES:
            v = dose_v[pos][m]
            print(f"    {pos:<8} {m:<12} {v['reading']:<13} median {v['median']:+.2f} "
                  f"[{v['min']:+.2f}, {v['max']:+.2f}]; ≤ −0.10 at {v['neg_at_0_10']}/{v['layers']}, "
                  f"≥ +0.10 at {v['pos_at_0_10']}/{v['layers']}")

    with open(os.path.join(args.out, f"{args.name}_summary.json"), "w") as f:
        json.dump(no_nan(dict(config=cfg, n=n, used=used, same_length=int(same_len.sum()),
                              boot=args.boot, check=check, results=res, verdict=verdict,
                              outcome=outcome, equal_length=sub_v, other_vs_alone=alone_v,
                              dose=dict(per_layer=dose, reading=dose_v))), f, indent=1)
    fig = os.path.join(args.out, f"{args.name}_summary.png")
    plot(res, layers, fig, f"Does lens disagreement fall when the model is told the fact? — "
         f"{cfg['model'].split('/')[-1]}",
         f"{n:,} PopQA facts, each read after its own statement and after another fact's; "
         f"K={lm['k']} ordinary bootstrap; the model then answers {100 * acc['told']:.0f}% "
         f"against {100 * acc['other']:.0f}%")
    print(f"\nfigure: {fig}")


if __name__ == "__main__":
    main()
