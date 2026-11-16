"""S5b, analysis — applies the reading fixed in the docstring of experiments/s5b_measure.py.

SPEC — fixed 2026-11-11 before any S5b prompt was run. The implementer must not edit this
docstring, must write and test this script on synthetic data before the measurement is run, and
must not change it after seeing real output except to fix a crash (and then must say what
changed). The script prints the sha256 of this docstring and of the s5b_measure.py docstring.

Input: results/phaseA/s5b_measures.npz, results/phaseA/s5b_facts.json.
Output: results/phaseA/s5b_analysis.log (stdout), s5b_summary.json, s5b_summary.png.

Statistic. r(A − B) = matched-pairs rank-biserial correlation of d = x_A − x_B over facts:
rank |d| (average ranks), r = sum(sign(d) · rank) / sum(rank), as PooledBootstrap.rank_biserial
in experiments/s5a_analysis.py. Intervals: 95% percentile over 2000 resamples of facts drawn
inside each relation (multinomial within relation, seed 0, as FactBootstrap in
experiments/s1_analysis.py), with the ranks held fixed. Relations are those of the facts file.
Mask per position: facts with no sink token at that position in any of the five conditions.

Log, in this order:
  1. the two docstring hashes; number of facts per relation and in total; facts used per position;
  2. Check: per condition, share of facts whose top token is the first token of f_o, of g_o;
     median log p of each; median output entropy; and whether the Check holds;
  3. Step 1: r(told − other) with interval at E10, E17, S17 for D_h, U_epi, raw_spread, and the
     label for each;
  4. Step 2: for every endpoint and measure, r with interval for wrong, answer, chain against
     other and for told − wrong, with the labels; then the pre-stated reading that applies at
     each endpoint for D_h, quoted from the measure script's docstring, or "mixture" with the
     labels listed;
  5. secondary tables: per layer 0-23 and position, r of told, wrong, answer, chain against
     other for D_h, U_epi, raw_spread (one table per measure and position; * marks an interval
     excluding zero); the same four contrasts at layers 8-20 for U_ale, KL, raw_err, est_norm,
     cos, and target_norm (target_norm has no layer); R2 of S5a for told − other at the three
     endpoints (PooledBootstrap.partial with a cubic in the within-relation rank of U_ale,
     ranks pooled over the two conditions, as in experiments/s5a_analysis.py).

Figure s5b_summary.png, in the style of experiments/s5a_analysis.plot (same surface, ink, grid
and axis colours, layers of interest shaded, dashed lines at ±0.10): two rows (last token,
subject token) by three columns (D_h, U_epi, raw spread); x = layer 0-23, y = r against other,
fixed range −1.04 to 1.04; four lines, 2 px, each labelled directly at its right end and in a
legend: told #2a78d6, wrong #eb6834, answer #1baf7a, chain #eda100; the 95% band drawn for told
only; a thin vertical line at the endpoint layers (10 and 17 in the top row, 17 in the bottom
row). Title: "What in being told the fact moves lens disagreement? — pythia-410m". Subtitle: the
number of facts and relations, and the Check percentages for told, wrong and other.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os

import numpy as np

from s1_analysis import AXIS, GRID, INK, INK2, INTEREST, MUTED, SURFACE, TRACK, no_nan, rank_within
from s5a_analysis import PooledBootstrap, cubic

HERE = os.path.dirname(os.path.abspath(__file__))
OTHERS = ("told", "wrong", "answer", "chain")          # each against ``other``
COLORS = {"told": "#2a78d6", "wrong": "#eb6834", "answer": "#1baf7a", "chain": "#eda100"}
PRIMARY = ("D_h", "U_epi", "raw_spread")
SECONDARY = ("U_ale", "KL", "raw_err", "est_norm", "cos")
KEY = {"D_h": "d_h", "U_epi": "epi", "raw_spread": "raw_spread", "U_ale": "ale", "KL": "lens_kl",
       "raw_err": "raw_err", "est_norm": "est_norm", "cos": "cos"}
ENDPOINTS = (("E10", "final", 10, +1), ("E17", "final", 17, -1), ("S17", "subject", 17, -1))
N_BOOT, SEED = 2000, 0


def doc_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def outcome_readings(doc):
    """The pre-stated readings, verbatim from the measure script's docstring: {condition: meaning}."""
    block = doc.split("What each outcome would mean, written before the run:\n")[1]
    block = block.split("\nMixtures are reported as mixtures.")[0]
    out, key = {}, None
    for line in block.split("\n"):
        if not line.strip():
            continue
        if line[:48].strip():
            key = line[:48].strip()
            out[key] = line[48:].strip()
        else:
            out[key] += " " + line[48:].strip()
    assert list(out) == ["wrong reproduces, truth shows no difference", "chain reproduces",
                         "answer reproduces", "none reproduces, truth matters"], list(out)
    return out


def excl(c):
    return c[1] > 0 or c[2] < 0


def step1_label(c, sign):
    ok = abs(c[0]) >= TRACK and np.sign(c[0]) == sign and excl(c)
    return "replicates" if ok else "does not replicate"


def step2_label(cx, ct):
    rx, rt = cx[0], ct[0]
    same = np.sign(rx) == np.sign(rt) and rx != 0
    if same and excl(cx) and abs(rx) >= 0.5 * abs(rt):
        return "reproduces"
    if same and excl(cx) and TRACK <= abs(rx) < 0.5 * abs(rt):
        return "partly"
    if np.sign(rx) == -np.sign(rt) and rx != 0 and abs(rx) >= TRACK and excl(cx):
        return "opposite"
    return "absent"


def truth_label(c):
    return "truth matters" if abs(c[0]) >= TRACK and excl(c) else "no difference"


def which_reading(labels, truth):
    """The pre-stated readings whose conditions hold."""
    rep = lambda x: labels[x] == "reproduces"
    hold = []
    if rep("wrong") and truth == "no difference":
        hold.append("wrong reproduces, truth shows no difference")
    if rep("chain"):
        hold.append("chain reproduces")
    if rep("answer"):
        hold.append("answer reproduces")
    if not any(rep(x) for x in ("wrong", "answer", "chain")) and truth == "truth matters":
        hold.append("none reproduces, truth matters")
    return hold


def fmt(c):
    return f"{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]"


def star(c):
    return f"{c[0]:+.2f}{'*' if excl(c) else ' '}"


def plot(table, check, n, n_rel, model, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"D_h": "D_h", "U_epi": "U_epi", "raw_spread": "raw spread"}
    rows = (("final", "Read at the last prompt token"), ("subject", "Read at the last subject token"))
    marks = {"final": (10, 17), "subject": (17,)}
    layers = np.arange(24)
    lo_i, hi_i = min(INTEREST), max(INTEREST)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True, sharey=True, facecolor=SURFACE)
    for i, (pos, ylabel) in enumerate(rows):
        for j, m in enumerate(PRIMARY):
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
            for yv in (-TRACK, TRACK):
                ax.axhline(yv, color=MUTED, lw=1, ls=(0, (3, 3)))
            for x in marks[pos]:
                ax.axvline(x, color=INK2, lw=0.6)
            for cond in OTHERS:
                v = np.array([table[pos][m][cond][str(l)] for l in layers], dtype=float)
                if cond == "told":
                    ax.fill_between(layers, v[:, 1], v[:, 2], color=COLORS[cond], alpha=0.18, lw=0)
                ax.plot(layers, v[:, 0], color=COLORS[cond], lw=2, solid_capstyle="round", label=cond)
                ok = np.flatnonzero(np.isfinite(v[:, 0]))
                if len(ok):
                    ax.text(layers[ok[-1]] + 0.4, v[ok[-1], 0], cond, color=COLORS[cond], fontsize=8,
                            va="center", ha="left")
            ax.set_ylim(-1.04, 1.04)
            ax.set_xlim(0, 23)
            ax.set_xticks(range(0, 24, 4))
            if i == 0:
                ax.set_title(names[m], fontsize=10.5, color=INK, loc="left", pad=8)
            if j == 0:
                ax.set_ylabel(f"{ylabel}\nr against other", fontsize=9, color=INK2)
            if i == 1:
                ax.set_xlabel("Layer", fontsize=9, color=INK2)
    axes[0, 2].text(hi_i, -1.0, "layers of interest ", fontsize=8, color=INK2, ha="right", va="bottom")
    handles = [plt.Line2D([], [], color=COLORS[c], lw=2, label=c) for c in OTHERS]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.955), ncol=4,
               frameon=False, fontsize=9, labelcolor=INK2, handlelength=1.6)
    fig.suptitle(f"What in being told the fact moves lens disagreement? — {model}", fontsize=12.5,
                 color=INK, x=0.012, ha="left")
    fig.text(0.012, 0.925, f"{n} facts in {n_rel} relations. Check: top token is the stated object's "
             f"first token for {100 * check['told_fo']:.0f}% under told (f_o), "
             f"{100 * check['wrong_go']:.0f}% under wrong (g_o); and is f_o's for "
             f"{100 * check['other_fo']:.0f}% under other", fontsize=9, color=INK2, ha="left")
    fig.text(0.012, 0.893, "Matched-pairs rank-biserial r of (condition − other); band: 95% interval "
             "for told. Dashed lines: ±0.10. Vertical lines: the endpoint layers.", fontsize=9,
             color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 0.985, 0.885))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", default="results/phaseA/s5b_measures.npz")
    ap.add_argument("--facts", default="results/phaseA/s5b_facts.json")
    ap.add_argument("--measure-script", default=os.path.join(HERE, "s5b_measure.py"))
    ap.add_argument("--out", default="results/phaseA")
    args = ap.parse_args()

    mdoc = ast.get_docstring(ast.parse(open(args.measure_script).read()), clean=False)
    readings = outcome_readings(mdoc)
    spec = json.load(open(args.facts))
    z = np.load(args.measures)
    cfg = json.loads(str(z["config"]))
    facts = spec["facts"]
    assert [f["id"] for f in facts] == [int(i) for i in z["ids"]], "facts file and measures differ"
    conds = [str(c) for c in z["conds"]]
    positions = [str(p) for p in z["positions"]]
    ci = {c: conds.index(c) for c in conds}
    props = [p for p in spec["templates"] if any(f["prop"] == p for f in facts)]
    rel = np.array([props.index(f["prop"]) for f in facts])
    n = len(facts)
    n_layers = z["d_h"].shape[2]
    layers = list(range(n_layers))
    interest = [l for l in layers if l in INTEREST]

    masks, boots = {}, {}
    for pi, pos in enumerate(positions):
        masks[pos] = (z[f"sink_{pos}"] == 0).all(axis=0)
        boots[pos] = PooledBootstrap(rel, masks[pos], N_BOOT, SEED)

    def x(meas, cond, pos, layer=None):
        a = z[KEY.get(meas, meas)][ci[cond], positions.index(pos)]
        return a if layer is None else a[layer]

    def r(meas, a, b, pos, layer=None):
        with np.errstate(invalid="ignore", divide="ignore"):
            return boots[pos].rank_biserial(x(meas, a, pos, layer) - x(meas, b, pos, layer))

    # ---- 1. header -----------------------------------------------------------------
    print(f"docstring sha256: s5b_analysis.py {doc_hash(__doc__)}, s5b_measure.py {doc_hash(mdoc)}")
    print(f"S5b on {n} facts in {len(props)} relations ({cfg['model']}); lens K={cfg['lens_meta']['k']}; "
          f"{N_BOOT} resamples inside relation, seed {SEED}")
    per_rel = {p: int((rel == k).sum()) for k, p in enumerate(props)}
    print("facts per relation: " + ", ".join(f"{p} {c}" for p, c in per_rel.items()) + f"; total {n}")
    used = {pos: int(masks[pos].sum()) for pos in positions}
    print(f"facts used (no sink token in any of the five conditions): final {used['final']}, "
          f"subject {used['subject']}")
    print("* = 95% interval excludes zero\n")

    # ---- 2. Check --------------------------------------------------------------------
    mf = masks["final"]
    check = {"per_condition": {}}
    print(f"Check — at the last token ({int(mf.sum())} facts)")
    print(f"  {'condition':<9} {'top=f_o':>8} {'top=g_o':>8} {'med logp f_o':>13} {'med logp g_o':>13} "
          f"{'med entropy':>12}")
    for c in conds:
        k = ci[c]
        row = dict(top_fo=float(z["top_is_fo"][k][mf].mean()), top_go=float(z["top_is_go"][k][mf].mean()),
                   median_logp_fo=float(np.median(z["logp_fo"][k][mf])),
                   median_logp_go=float(np.median(z["logp_go"][k][mf])),
                   median_model_ent=float(np.median(z["model_ent"][k][mf])))
        check["per_condition"][c] = row
        print(f"  {c:<9} {100 * row['top_fo']:>7.1f}% {100 * row['top_go']:>7.1f}% "
              f"{row['median_logp_fo']:>+13.2f} {row['median_logp_go']:>+13.2f} "
              f"{row['median_model_ent']:>12.2f}")
    pc = check["per_condition"]
    check.update(told_fo=pc["told"]["top_fo"], wrong_go=pc["wrong"]["top_go"], other_fo=pc["other"]["top_fo"])
    check["holds"] = bool(check["told_fo"] >= 0.5 and check["wrong_go"] >= 0.5 and check["other_fo"] <= 0.2)
    print(f"  Check {'HOLDS' if check['holds'] else 'FAILS'}: top token = f_o under told "
          f"{100 * check['told_fo']:.1f}% (≥ 50%), = g_o under wrong {100 * check['wrong_go']:.1f}% "
          f"(≥ 50%), = f_o under other {100 * check['other_fo']:.1f}% (≤ 20%)\n")

    # ---- 3. Step 1 -------------------------------------------------------------------
    step1 = {}
    print("Step 1 — replication, r(told − other)")
    for name, pos, l, sign in ENDPOINTS:
        step1[name] = {}
        for m in PRIMARY:
            c = r(m, "told", "other", pos, l)
            step1[name][m] = dict(r=c, label=step1_label(c, sign))
            print(f"  {name} ({pos}, layer {l}, S5a sign {'+' if sign > 0 else '−'})  {m:<10} "
                  f"{fmt(c)}  {step1[name][m]['label']}")
    print()

    # ---- 4. Step 2 -------------------------------------------------------------------
    step2, verdict = {}, {}
    print("Step 2 — decomposition, r(X − other) against r_T = r(told − other); truth = r(told − wrong)")
    for name, pos, l, sign in ENDPOINTS:
        step2[name] = {}
        for m in PRIMARY:
            ct = step1[name][m]["r"]
            applies = step1[name][m]["label"] == "replicates"
            cell = dict(applies=applies, r_T=ct)
            print(f"  {name} {m:<10} r_T {fmt(ct)}"
                  f"{'' if applies else '  (does not replicate: Step 2 does not apply)'}")
            labels = {}
            for xc in ("wrong", "answer", "chain"):
                cx = r(m, xc, "other", pos, l)
                labels[xc] = step2_label(cx, ct)
                cell[xc] = dict(r=cx, label=labels[xc])
                print(f"      {xc:<7} − other  {fmt(cx)}  {labels[xc]}")
            cw = r(m, "told", "wrong", pos, l)
            cell["truth"] = dict(r=cw, label=truth_label(cw))
            print(f"      told − wrong    {fmt(cw)}  {cell['truth']['label']}")
            step2[name][m] = cell
    print("\n  Pre-stated reading for D_h")
    for name, pos, l, sign in ENDPOINTS:
        cell = step2[name]["D_h"]
        labels = {xc: cell[xc]["label"] for xc in ("wrong", "answer", "chain")}
        listed = (f"wrong {labels['wrong']}, answer {labels['answer']}, chain {labels['chain']}, "
                  f"{cell['truth']['label']}")
        if not cell["applies"]:
            verdict[name] = dict(reading="does not replicate", labels=listed)
            print(f"    {name}: does not replicate; no reading")
            continue
        hold = which_reading(labels, cell["truth"]["label"])
        if len(hold) == 1:
            verdict[name] = dict(reading=hold[0], meaning=readings[hold[0]], labels=listed)
            print(f"    {name}: \"{hold[0]}\" — \"{readings[hold[0]]}\"  ({listed})")
        else:
            verdict[name] = dict(reading="mixture", applicable=hold, labels=listed)
            print(f"    {name}: mixture — {listed}")
    print()

    # ---- 5. secondary ----------------------------------------------------------------
    table = {pos: {m: {cond: {} for cond in OTHERS} for m in PRIMARY + SECONDARY} for pos in positions}
    for pos in positions:
        for m in PRIMARY + SECONDARY:
            for cond in OTHERS:
                for l in layers:
                    table[pos][m][cond][str(l)] = r(m, cond, "other", pos, l)
    tnorm = {pos: {cond: r("target_norm", cond, "other", pos) for cond in OTHERS} for pos in positions}

    print("Secondary, descriptive — r(condition − other)")
    for m in PRIMARY:
        for pos in ("final", "subject"):
            print(f"{m}, {pos} position")
            print(f"{'layer':>5} " + " ".join(f"{c:>8}" for c in OTHERS))
            for l in layers:
                print(f"{l:>5} " + " ".join(f"{star(table[pos][m][c][str(l)]):>8}" for c in OTHERS))
            print()
    for m in SECONDARY:
        for pos in ("final", "subject"):
            print(f"{m}, {pos} position, layers {interest[0]}-{interest[-1]}")
            print(f"{'layer':>5} " + " ".join(f"{c:>8}" for c in OTHERS))
            for l in interest:
                print(f"{l:>5} " + " ".join(f"{star(table[pos][m][c][str(l)]):>8}" for c in OTHERS))
            print()
    print("target_norm (no layer)")
    print(f"{'position':>8} " + " ".join(f"{c:>8}" for c in OTHERS))
    for pos in ("final", "subject"):
        print(f"{pos:>8} " + " ".join(f"{star(tnorm[pos][c]):>8}" for c in OTHERS))
    print()

    r2 = {}
    print("R2 of S5a — told − other, cubic in the within-relation rank of U_ale held fixed "
          "(partial ρ with told)")
    for name, pos, l, sign in ENDPOINTS:
        mask = masks[pos]
        rel2, mask2 = np.tile(rel, 2), np.tile(mask, 2)
        rs2 = lambda a, b: rank_within(np.concatenate([a, b]).astype(np.float64), rel2, mask2)
        cond = rs2(np.ones(n), np.zeros(n))
        ale2 = rs2(x("U_ale", "told", pos, l), x("U_ale", "other", pos, l))
        r2[name] = {}
        for m in PRIMARY:
            v = boots[pos].partial(rs2(x(m, "told", pos, l), x(m, "other", pos, l)), cond, cubic(ale2))
            r2[name][m] = v
            print(f"  R2 {name} ({pos}, layer {l})  {m:<10} {fmt(v)}")

    with open(os.path.join(args.out, "s5b_summary.json"), "w") as f:
        json.dump(no_nan(dict(
            docstring_sha256=dict(analysis=doc_hash(__doc__), measure=doc_hash(mdoc)), config=cfg,
            n=n, facts_per_relation=per_rel, used=used, boot=N_BOOT, seed=SEED, check=check,
            step1=step1, step2=step2, reading_D_h=verdict, secondary=table, target_norm=tnorm,
            r2=r2)), f, indent=1)
    fig = os.path.join(args.out, "s5b_summary.png")
    plot(table, check, n, len(props), cfg["model"].split("/")[-1], fig)
    print(f"\nfigure: {fig}")


if __name__ == "__main__":
    main()
