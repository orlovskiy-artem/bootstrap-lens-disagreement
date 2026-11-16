"""S1 / gate G2, analysis — applies the reading fixed in s1_measure.py before the run.

All correlations are Spearman within relation: every variable is ranked inside
its relation, centred and scaled by the relation's size, and the pooled scores
are correlated. "Given C" regresses both sides on the scores of C first.
Intervals are 95% percentile intervals over 1000 resamples of facts, drawn inside
each relation, with the ranks held fixed (as in S0).

    K0  nothing held fixed
    K1  subject-token rarity (count of subject tokens; mean and minimum log
        frequency of those tokens in the lens's fitting documents; at the subject
        position also the frequency of the token being read)
    K2  K1 + U_ale at the same layer and position
    K3  K2 + the model's own output entropy for the object      (secondary)
    K4  K1 + leverage of the state at the same layer            (secondary)

    F1  log10(1 + Pile count of the subject)                    (primary)
    F2  log10(1 + Pile count of subject AND object)             (secondary)
    F3  log10(PopQA page views of the subject)                  (secondary)

Exploratory, added after the first look at the results (2026-11-10), to explain
them; none of it enters the pre-registered reading:

    K1a / K1b   K1 split into the number of subject tokens alone and the token
                frequencies alone, to see which one turns the raw association
    knowledge   each measure against what the model does on the fact (log p of
                the object's first token; accepted answer in the continuation),
                given K1 and given K3, at the final position
    relations   per relation: how often the model is right, whether frequency
                relates to that, and the K1-controlled association averaged over
                the layers of interest
    F2 checks   added once the pair counts were in: F2 against the model's
                knowledge with the object's page views and F1 held fixed, and the
                F2 reading at the final position with those also held fixed, on
                all facts and on the exactly counted pairs alone
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata

INTEREST = range(8, 21)
EPI_MEASURES = ("U_epi", "U_epi/U_tot", "D_h", "D_z")
MEASURES = ("U_ale",) + EPI_MEASURES
POSITIONS = ("subject", "final")
COVS = ("K0", "K1", "K2", "K3", "K4")
FREQS = ("F1", "F2", "F3")
TRACK, WEAK = 0.10, 0.05
F2_COVS = ("K0", "K1", "K2", "K1+obj", "K1+F1")

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_CTRL, C_RAW = "#2a78d6", "#eb6834"


def rank_within(x, rel, mask):
    """Centred within-relation ranks, scaled by relation size; zero outside ``mask``."""
    out = np.zeros(len(x))
    for r in np.unique(rel[mask]):
        m = mask & (rel == r)
        rk = rankdata(x[m])
        out[m] = (rk - rk.mean()) / m.sum()
    return out


class FactBootstrap:
    """Partial correlations with intervals over facts resampled inside each relation."""

    def __init__(self, rel, mask, n_boot=1000, seed=0):
        rng = np.random.default_rng(seed)
        self.idx = np.flatnonzero(mask)
        relm = rel[self.idx]
        self.w = np.zeros((n_boot, len(self.idx)))
        for r in np.unique(relm):
            j = np.flatnonzero(relm == r)
            self.w[:, j] = rng.multinomial(len(j), np.full(len(j), 1 / len(j)), size=n_boot)

    def partial(self, a, b, covs=()):
        """[rho, lo, hi]; NaN if either side is constant within every relation.

        That happens at layer 0 of the final position: h_0 is the embedding of the
        token being read, which is the same for every fact of a relation.
        """
        if not a[self.idx].any() or not b[self.idx].any():
            return [float("nan")] * 3
        covs = [c for c in covs if c[self.idx].any()]         # a constant covariate holds nothing fixed
        cols = [np.ones(len(self.idx))] + [c[self.idx] for c in covs] + [a[self.idx], b[self.idx]]
        z = np.column_stack(cols)
        q = z.shape[1]
        p = q - 2
        outer = (z[:, :, None] * z[:, None, :]).reshape(len(z), q * q)

        def r_of(gram):                                   # [B, q*q] weighted Gram matrices
            g = gram.reshape(-1, q, q)
            gcy = g[:, :p, p:]
            s = g[:, p:, p:] - np.swapaxes(gcy, 1, 2) @ np.linalg.solve(g[:, :p, :p], gcy)
            return s[:, 0, 1] / np.sqrt(s[:, 0, 0] * s[:, 1, 1])

        lo, hi = np.percentile(r_of(self.w @ outer), [2.5, 97.5])
        return [float(r_of(outer.sum(0)[None])[0]), float(lo), float(hi)]


def partial_point(a, b, covs, idx):
    """Partial correlation on the facts ``idx`` (no interval)."""
    z = np.column_stack([np.ones(len(idx))] + [c[idx] for c in covs if c[idx].any()])
    res = lambda y: y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    ra, rb = res(a[idx]), res(b[idx])
    den = np.sqrt((ra @ ra) * (rb @ rb))
    return float(ra @ rb / den) if den > 0 else float("nan")


def reading(rows):
    """The pre-registered label for [(rho, lo, hi)] at the layers of interest."""
    need = (len(rows) + 1) // 2
    neg = lambda thr: sum(r <= -thr and hi < 0 for r, lo, hi in rows)
    pos = lambda thr: sum(r >= thr and lo > 0 for r, lo, hi in rows)
    label = ("tracks" if neg(TRACK) >= need else "reversed" if pos(TRACK) >= need
             else "weak" if neg(WEAK) >= need else "weakly reversed" if pos(WEAK) >= need
             else "nothing")
    rho = [r for r, _, _ in rows]
    return dict(reading=label, median=float(np.median(rho)), min=float(min(rho)),
                max=float(max(rho)), neg_at_0_10=neg(TRACK), pos_at_0_10=pos(TRACK),
                neg_at_0_05=neg(WEAK), pos_at_0_05=pos(WEAK), layers=len(rows))


def f2_checks(z, rel, freq, o_pop, mask, layers, n_boot):
    """Exploratory: F2 on the facts in ``mask``, read at the final position.

    Against the model's knowledge, alone and with the object's page views and F1
    held fixed; and the reading of each measure against F2 with nothing, K1, K2,
    K1 + object page views, and K1 + F1 held fixed.
    """
    boot = FactBootstrap(rel, mask, n_boot)
    rs = lambda x: rank_within(np.asarray(x, dtype=np.float64), rel, mask)
    f1, f2, obj = rs(freq["F1"]), rs(freq["F2"]), rs(np.log10(np.maximum(o_pop, 1)))
    k1 = [rs(z["n_subj_tok"]), rs(z["subj_logfreq_mean"]), rs(z["subj_logfreq_min"])]
    lp, right = rs(z["logp_obj"]), rs(z["correct"])
    pi = POSITIONS.index("final")
    cells = {c: {m: [] for m in MEASURES if not (m == "U_ale" and c == "K2")} for c in F2_COVS}
    for l in layers:
        epi, tot = z["epi"][pi, l], z["tot"][pi, l]
        ale = rs(z["ale"][pi, l])
        ms = {"U_ale": ale, "U_epi": rs(epi), "U_epi/U_tot": rs(epi / tot),
              "D_h": rs(z["d_h"][pi, l]), "D_z": rs(z["d_z"][pi, l])}
        covs = {"K0": [], "K1": k1, "K2": k1 + [ale], "K1+obj": k1 + [obj], "K1+F1": k1 + [f1]}
        for c, row in cells.items():
            for m in row:
                row[m].append(tuple(boot.partial(ms[m], f2, covs[c])))
    return dict(facts=int(mask.sum()),
                logp_obj=boot.partial(lp, f2), logp_obj_given_obj_f1=boot.partial(lp, f2, [obj, f1]),
                correct=boot.partial(right, f2), correct_given_obj_f1=boot.partial(right, f2, [obj, f1]),
                obj_logp_obj=boot.partial(lp, obj), obj_f2=boot.partial(f2, obj),
                labels={c: {m: reading(v) for m, v in row.items()} for c, row in cells.items()})


def fmt(c):
    if np.isnan(c[0]):
        return "—"
    return f"{c[0]:+.2f}{'*' if c[1] > 0 or c[2] < 0 else ' '}"


def no_nan(x):
    """NaN -> None, so the summary is strict JSON."""
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [no_nan(v) for v in x]
    return None if isinstance(x, float) and np.isnan(x) else x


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
    get = lambda pos, cov, m: np.array([res[pos]["F1"][cov][m][str(l)] for l in layers])
    every = np.concatenate([get(p, c, m) for p, _ in rows for c in ("K0", "K1") for m in MEASURES])
    ymin, ymax = min(np.nanmin(every[:, 1]), -0.2) - 0.04, max(np.nanmax(every[:, 2]), 0.2) + 0.04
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
            raw, ctrl = get(pos, "K0", m), get(pos, "K1", m)
            ax.plot(layers, raw[:, 0], color=C_RAW, lw=2, solid_capstyle="round")
            ax.fill_between(layers, ctrl[:, 1], ctrl[:, 2], color=C_CTRL, alpha=0.18, lw=0)
            ax.plot(layers, ctrl[:, 0], color=C_CTRL, lw=2, solid_capstyle="round")
            ax.set_ylim(ymin, ymax)
            ax.set_xticks(range(0, 24, 4))
            if i == 0:
                ax.set_title(names[m], fontsize=10.5, color=INK, loc="left", pad=8)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9, color=INK2)
            if i == 1:
                ax.set_xlabel("Layer", fontsize=9, color=INK2)
    axes[0, 4].text(hi_i, ymin + 0.02, "layers of interest ", fontsize=8, color=INK2, ha="right",
                    va="bottom")
    handles = [plt.Line2D([], [], color=C_RAW, lw=2, label="Nothing held fixed"),
               plt.Line2D([], [], color=C_CTRL, lw=2,
                          label="Rarity of the subject's tokens held fixed (band: 95% interval)")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.955), ncol=2,
               frameon=False, fontsize=9, labelcolor=INK2, handlelength=1.6)
    fig.suptitle(title, fontsize=12.5, color=INK, x=0.012, ha="left")
    fig.text(0.012, 0.925, subtitle, fontsize=9, color=INK2, ha="left")
    fig.text(0.012, 0.893, "Dashed lines: ±0.10, the threshold fixed in advance. The epistemic "
             "reading predicts values below −0.10 for the four disagreement measures and none "
             "for U_ale.", fontsize=9, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", default="results/phaseA/s1_facts.json")
    ap.add_argument("--measures", default="results/phaseA/s1_measures.npz")
    ap.add_argument("--out", default="results/phaseA")
    ap.add_argument("--name", default="s1")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    spec = json.load(open(args.facts))
    z = np.load(args.measures)
    cfg = json.loads(str(z["config"]))
    by_id = {f["id"]: f for f in spec["facts"]}
    facts = [by_id[int(i)] for i in z["ids"]]
    n = len(facts)
    props = list(spec["templates"])
    rel = np.array([props.index(f["prop"]) for f in facts])
    have = np.array([f["count_s"] is not None for f in facts])
    pairs = all(f["count_so"] is not None for f in facts)      # F2 only once every pair is counted
    freqs = FREQS if pairs else tuple(f for f in FREQS if f != "F2")
    num = lambda key: np.array([0 if f[key] is None else f[key] for f in facts], dtype=np.float64)
    freq = {"F1": np.log10(1 + num("count_s")), "F2": np.log10(1 + num("count_so")),
            "F3": np.log10(np.maximum(num("s_pop"), 1))}
    layers = list(range(z["epi"].shape[1]))
    interest = [l for l in layers if l in INTEREST]

    res, check, used = {}, {}, {}
    expl = dict(split={c: {m: {} for m in MEASURES} for c in ("K1a", "K1b")},
                knowledge={t: {c: {m: {} for m in EPI_MEASURES} for c in ("K1", "K3")}
                           for t in ("logp_obj", "correct")},
                relations=[])
    for pi, pos in enumerate(POSITIONS):
        mask = have & (z[f"sink_{pos}"] == 0)
        used[pos] = int(mask.sum())
        boot = FactBootstrap(rel, mask, args.boot)
        rs = lambda x: rank_within(np.asarray(x, dtype=np.float64), rel, mask)
        f_rank = {k: rs(freq[k]) for k in freqs}
        k1 = [rs(z["n_subj_tok"]), rs(z["subj_logfreq_mean"]), rs(z["subj_logfreq_min"])]
        if pos == "subject":
            k1.append(rs(z["subj_logfreq_last"]))
        ent = rs(z["model_ent"])
        per_rel = {}
        out = {f: {c: {m: {} for m in MEASURES} for c in COVS} for f in freqs}
        for l in layers:
            epi, tot = z["epi"][pi, l], z["tot"][pi, l]
            ale, lev = rs(z["ale"][pi, l]), rs(z["leverage"][pi, l])
            ms = {"U_ale": ale, "U_epi": rs(epi), "U_epi/U_tot": rs(epi / tot),
                  "D_h": rs(z["d_h"][pi, l]), "D_z": rs(z["d_z"][pi, l])}
            covs = {"K0": [], "K1": k1, "K2": k1 + [ale], "K3": k1 + [ale, ent], "K4": k1 + [lev]}
            for f in freqs:
                for c in COVS:
                    for m in MEASURES:
                        if m == "U_ale" and c in ("K2", "K3"):
                            continue
                        out[f][c][m][str(l)] = boot.partial(ms[m], f_rank[f], covs[c])
            if pos == "final":                                   # exploratory
                for c, cv in (("K1a", k1[:1]), ("K1b", k1[1:])):
                    for m in MEASURES:
                        expl["split"][c][m][str(l)] = boot.partial(ms[m], f_rank["F1"], cv)
                for t in expl["knowledge"]:
                    for c in ("K1", "K3"):
                        for m in EPI_MEASURES:
                            expl["knowledge"][t][c][m][str(l)] = boot.partial(
                                ms[m], rs(z[t]), covs[c])
                if l in INTEREST:
                    for r in range(len(props)):
                        idx = np.flatnonzero(mask & (rel == r))
                        per_rel.setdefault(r, {m: [] for m in MEASURES})
                        for m in MEASURES:
                            per_rel[r][m].append(partial_point(ms[m], f_rank["F1"], k1, idx))
        res[pos] = out
        if pos == "final":
            f1 = f_rank["F1"]
            check = dict(
                logp_obj=boot.partial(rs(z["logp_obj"]), f1),
                logp_any=boot.partial(rs(z["logp_any"]), f1),
                correct=boot.partial(rs(z["correct"]), f1),
                top1=boot.partial(rs(z["rank_obj"] == 0), f1),
                model_entropy=boot.partial(ent, f1),
                f1_f3=boot.partial(f_rank["F3"], f1),
                f1_n_subj_tok=boot.partial(k1[0], f1), f1_subj_logfreq_mean=boot.partial(k1[1], f1),
                f1_subj_logfreq_min=boot.partial(k1[2], f1))
            if pairs:
                check.update(f1_f2=boot.partial(f_rank["F2"], f1),
                             f2_logp_obj=boot.partial(rs(z["logp_obj"]), f_rank["F2"]),
                             f2_correct=boot.partial(rs(z["correct"]), f_rank["F2"]))
            for r, name in enumerate(props):
                idx = np.flatnonzero(mask & (rel == r))
                expl["relations"].append(dict(
                    relation=name, facts=len(idx), accuracy=float(z["correct"][idx].mean()),
                    f1_logp_obj=partial_point(rs(z["logp_obj"]), f1, [], idx),
                    f1_correct=partial_point(rs(z["correct"]), f1, [], idx),
                    **{m: float(np.mean(per_rel[r][m])) for m in MEASURES}))
            third = np.digitize(f1[mask], np.quantile(f1[mask], [1 / 3, 2 / 3]))
            check["by_third"] = [dict(
                facts=int((third == t).sum()),
                median_count=float(np.median(num("count_s")[mask][third == t])),
                answer_in_continuation=float(z["correct"][mask][third == t].mean()),
                first_token_top1=float((z["rank_obj"][mask][third == t] == 0).mean()),
                model_entropy=float(z["model_ent"][mask][third == t].mean())) for t in range(3)]

    approx = np.array([bool(f["count_so_approx"]) for f in facts])
    if pairs:                                                    # exploratory
        base = have & (z["sink_final"] == 0)
        expl["f2"] = {k: f2_checks(z, rel, freq, num("o_pop"), m, interest, args.boot)
                      for k, m in (("all", base), ("exact", base & ~approx))}

    # ---- report ---------------------------------------------------------------
    cs = num("count_s")[have]
    print(f"S1 on {n} facts, {len(props)} relations ({cfg['model']}); counts missing for "
          f"{int((~have).sum())}; used at subject position {used['subject']}, at final {used['final']}")
    print(f"subject count in the Pile: min {cs.min():.0f}, quartiles "
          f"{np.percentile(cs, 25):.0f} / {np.percentile(cs, 50):.0f} / {np.percentile(cs, 75):.0f}, "
          f"max {cs.max():.0f}; zero for {100 * (cs == 0).mean():.1f}%")
    if pairs:
        print(f"subject-and-object count: zero for {100 * (num('count_so') == 0).mean():.1f}%; an "
              f"estimate rather than exact for {100 * approx.mean():.1f}% (subject or object above "
              f"500,000 occurrences), and zero for {100 * (num('count_so')[approx] == 0).mean():.1f}% "
              f"of those")
    else:
        print("subject-and-object counts are not all fetched yet: F2 is left out of this run")
    print("* = 95% interval over resampled facts excludes zero\n")
    print("Check — does frequency relate to what the model knows? (within-relation Spearman with F1)")
    for k, label in (("logp_obj", "log p(object's first token)"), ("logp_any", "same, best accepted answer"),
                     ("correct", "accepted answer in the continuation"), ("top1", "object's first token is top-1"),
                     ("model_entropy", "model's output entropy"), ("f1_f2", "F2, co-occurrence count"),
                     ("f1_f3", "F3, page views"), ("f1_n_subj_tok", "number of subject tokens"),
                     ("f1_subj_logfreq_mean", "mean log frequency of subject tokens"),
                     ("f1_subj_logfreq_min", "minimum log frequency of subject tokens")):
        if k in check:
            c = check[k]
            print(f"  {label:<40} {fmt(c)}  [{c[1]:+.2f}, {c[2]:+.2f}]")
    if pairs:
        print(f"  with F2 instead: log p(object) {fmt(check['f2_logp_obj'])}, accepted answer "
              f"{fmt(check['f2_correct'])}")
    for t, row in zip(("rarest third", "middle third", "most frequent third"), check["by_third"]):
        print(f"  {t:<20} {row['facts']:>4} facts, median count {row['median_count']:>9.0f}: answer in "
              f"continuation {100 * row['answer_in_continuation']:.1f}%, first token top-1 "
              f"{100 * row['first_token_top1']:.1f}%, output entropy {row['model_entropy']:.2f}")

    head = " ".join(f"{m:>12}" for m in MEASURES)
    for pos in ("final", "subject"):
        for f in freqs:
            for left, right in (("K0", "K1"), ("K2", "K4")):
                if f != "F1" and left == "K2":
                    continue
                print(f"\n{pos} position, {f}: partial Spearman with frequency — {left}  |  {right}")
                print(f"{'layer':>5} {head}  | {head}")
                for l in layers:
                    cell = lambda c, m: (fmt(res[pos][f][c][m][str(l)])
                                         if str(l) in res[pos][f][c][m] else "—")
                    print(f"{l:>5} " + " ".join(f"{cell(left, m):>12}" for m in MEASURES) + "  | "
                          + " ".join(f"{cell(right, m):>12}" for m in MEASURES))

    at = lambda pos, f, c, m: [tuple(res[pos][f][c][m][str(l)]) for l in interest]
    labels = {pos: {f: {c: {m: reading(at(pos, f, c, m)) for m in MEASURES
                            if not (m == "U_ale" and c in ("K2", "K3"))}
                        for c in COVS} for f in freqs} for pos in POSITIONS}
    fin = labels["final"]["F1"]
    k2 = [fin["K2"][m]["reading"] for m in EPI_MEASURES]
    informative = bool(check["logp_obj"][0] > 0 and check["logp_obj"][1] > 0)
    g2 = bool(fin["K1"]["U_epi"]["reading"] == "tracks"
              and fin["K1"]["U_ale"]["reading"] not in ("tracks", "reversed"))
    g2p = ("PASS" if sum(x == "tracks" for x in k2) >= 3
           else "REVERSED" if sum(x == "reversed" for x in k2) >= 3
           else "no consistent frequency signal")
    verdict = dict(layers_of_interest=interest, informative=informative, g2_passed=g2, g2_prime=g2p,
                   labels=labels)

    print(f"\nPre-registered reading, layers {interest[0]}-{interest[-1]} ({len(interest)} layers)")
    print(f"  Check  frequency relates to the model's knowledge: {'yes' if informative else 'NO'} "
          f"(ρ with log p(object) {fmt(check['logp_obj'])})")
    print(f"  G2     U_epi {fin['K1']['U_epi']['reading']}, U_ale {fin['K1']['U_ale']['reading']} "
          f"(final position, F1, K1): {'PASS' if g2 else 'FAIL'}")
    print(f"  G2′    with U_ale also held fixed (K2): {g2p}")
    for pos in ("final", "subject"):
        for f in freqs:
            print(f"  {pos} position, {f}")
            for c in COVS:
                row = labels[pos][f][c]
                print(f"    {c}  " + "  ".join(
                    f"{m} {row[m]['reading']} ({row[m]['median']:+.2f})" for m in row))

    print("\nEXPLORATORY — added after the first look at the results; not pre-registered")
    print("\nFinal position, F1. Which part of K1 turns the raw association?")
    print("  K1a = number of subject tokens only  |  K1b = subject-token frequencies only")
    print(f"{'layer':>5} {head}  | {head}")
    for l in layers:
        print(f"{l:>5} " + " ".join(f"{fmt(expl['split']['K1a'][m][str(l)]):>12}" for m in MEASURES)
              + "  | " + " ".join(f"{fmt(expl['split']['K1b'][m][str(l)]):>12}" for m in MEASURES))
    for c in ("K1a", "K1b"):
        row = {m: reading([tuple(expl["split"][c][m][str(l)]) for l in interest]) for m in MEASURES}
        expl["split"][c]["labels"] = row
        print(f"  {c}  " + "  ".join(f"{m} {row[m]['reading']} ({row[m]['median']:+.2f})" for m in row))

    head4 = " ".join(f"{m:>12}" for m in EPI_MEASURES)
    for t, name in (("logp_obj", "log p(object's first token)"),
                    ("correct", "accepted answer in the continuation")):
        print(f"\nFinal position: disagreement against {name} — given K1  |  given K3")
        print(f"{'layer':>5} {head4}  | {head4}")
        for l in layers:
            print(f"{l:>5} " + " ".join(f"{fmt(expl['knowledge'][t]['K1'][m][str(l)]):>12}"
                                        for m in EPI_MEASURES) + "  | "
                  + " ".join(f"{fmt(expl['knowledge'][t]['K3'][m][str(l)]):>12}" for m in EPI_MEASURES))

    print("\nPer relation (final position, F1): model accuracy; Spearman of frequency with the "
          "model's knowledge;\npartial Spearman of each measure with frequency given K1, averaged "
          f"over layers {interest[0]}-{interest[-1]}")
    print(f"{'relation':<16} {'facts':>5} {'right':>6} {'F1~logp':>8} {'F1~right':>9} {head}")
    for row in expl["relations"]:
        print(f"{row['relation']:<16} {row['facts']:>5} {100 * row['accuracy']:>5.1f}% "
              f"{row['f1_logp_obj']:>+8.2f} {row['f1_correct']:>+9.2f} "
              + " ".join(f"{row[m]:>+12.2f}" for m in MEASURES))
    print("relations with a positive average: " + ", ".join(
        f"{m} {sum(row[m] > 0 for row in expl['relations'])}/{len(props)}" for m in MEASURES))

    if "f2" in expl:
        ci = lambda c: f"{fmt(c).strip()} [{c[1]:+.2f}, {c[2]:+.2f}]"
        print("\nFinal position, F2 (co-occurrence): does it relate to the model's knowledge, and does "
              "its reading hold\non exactly counted pairs, and with the object's page views (obj) or F1 "
              "also held fixed?")
        for k, title in (("all", "all facts"), ("exact", "exactly counted pairs only")):
            e = expl["f2"][k]
            print(f"  {title}: {e['facts']} facts")
            print(f"    F2 with log p(object) {ci(e['logp_obj'])}; given obj and F1 "
                  f"{ci(e['logp_obj_given_obj_f1'])}")
            print(f"    F2 with accepted answer {ci(e['correct'])}; given obj and F1 "
                  f"{ci(e['correct_given_obj_f1'])}")
            print(f"    obj with log p(object) {ci(e['obj_logp_obj'])}; obj with F2 {ci(e['obj_f2'])}")
            for c, row in e["labels"].items():
                print(f"    {c:<7} " + "  ".join(
                    f"{m} {row[m]['reading']} ({row[m]['median']:+.2f})" for m in row))

    with open(os.path.join(args.out, f"{args.name}_summary.json"), "w") as fh:
        json.dump(no_nan(dict(config=cfg, n=n, used=used, boot=args.boot, check=check,
                              results=res, verdict=verdict, exploratory=expl)), fh, indent=1)
    fig = os.path.join(args.out, f"{args.name}_summary.png")
    plot(res, layers, fig,
         f"Does lens disagreement fall as the subject gets more frequent? — {cfg['model'].split('/')[-1]}",
         f"Rank correlation with the subject's count in the Pile, within relation; {used['final']:,} facts, "
         f"{len(props)} relations; K={cfg['lens_meta']['k']} ordinary bootstrap")
    print(f"\nfigure: {fig}")


if __name__ == "__main__":
    main()
