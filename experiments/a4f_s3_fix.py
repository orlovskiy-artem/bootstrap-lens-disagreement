"""A4f, S3 corrected — the subject-position secondary with that position's model quantities.

SPEC AND RULE — fixed 2026-11-16 at 20:35, after A4f was analysed and reviewed (Codex, message 13,
results/phaseA/review_codex_2026-11-15.txt). The defect: a4_analysis.py's S3 (subject position,
covariates P) took the model's output entropy and top probability from the FINAL position
(fm["model_ent"], fm["model_pmax"]), while its docstring says "covariates P (with that position's
quantities)". Its labels were all "nothing". The primary analysis is not affected. The
implementer must not edit this docstring. The script prints, as its first line,
hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16], then the docstring hashes of
a4_analysis.py, a4_measure.py and a4f_gate.py.

Step 1, model quantities at the subject position. Load EleutherAI/pythia-1.4b at the commit of
results/phaseA/a4f_gate.json, float32, CPU, threads <= 16, `nice -n 10`, offline. For each of
the 1,979 facts of results/phaseA/a4f_facts_model.npz, in order, build the prompt and the
subject position exactly as a4_measure.py does (few-shot prompt; last token of the subject in
the query line), run the full prompt, and take the model's next-token distribution at the
subject position (log_softmax of the logits there, in float64). Record its entropy and its top
probability.
Checks (all must hold, else stop):
  (a) the subject position equals pos_index[1] of results/phaseA/a4f_measures.npz for every fact;
  (b) at the final position, the recomputed entropy equals fm["model_ent"] within 1e-3 nats;
  (c) at the subject position, the entropy equals s_ce[1, l] - s_kl[1, l] of a4f_measures.npz
      within 1e-3 nats at every layer l (that difference is the model's entropy there, computed
      through the float64 decoder).
Save results/phaseA/a4f_s3_model.npz (ids, subject-position entropy and top probability, final-
position entropy recomputed).

Step 2, the analysis. The S3 analysis of a4_analysis.py exactly — subject position (row 1),
label `correct`, the informative relations of a4f_gate.json, covariates P, the statistic, the
1,000 within-relation resamples with seed 0, the labels (KNOWN) — with one change: in P, the
model's output entropy and top probability are the subject-position ones of step 1. Reuse
a4_analysis.py's module-level functions and the imports it uses (s1_analysis, s5a_analysis);
its covariate and run code is nested inside main(), so it may be restated here with that one
change.
Reproduction check, before the corrected run: the same code fed the final-position quantities
must reproduce the rho and intervals of results/phaseA/a4f.json, results.secondary.S3, to 1e-12.

Report: the corrected table and labels beside the defective S3's; verdict() of a4_analysis
applied to the corrected labels, printed as descriptive (S3 is a secondary and has no
registered verdict). Secondary, descriptive: covariates P with BOTH positions' model entropy and
top probability.

Reading (registered). The corrected S3 replaces the defective one in every document. If every
label is "nothing": "the subject position, with its own model quantities held fixed, shows no
measure meeting the registered criterion; S3's earlier reading stands, now for the right
reason". If any label is not "nothing": report it as a secondary finding at the subject position
of pythia-1.4b with few-shot prompts; it does not change the primary verdict (NOTHING) and makes
no claim beyond that position, model, fact set and set of demonstrations.
Expected before the run: every label "nothing".

Outputs: results/phaseA/a4f_s3_fix.log, results/phaseA/a4f_s3_fix.json,
results/phaseA/a4f_s3_model.npz.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

import a4_analysis
from a4_analysis import CHECK, EPI4, KNOWN, LAYERS, N_BOOT, POSITIONS, SEED, Tee, doc_hash, fmt, label, verdict
from s1_analysis import FactBootstrap, rank_within
from s5a_analysis import cubic

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "EleutherAI/pythia-1.4b"
TEMPLATES = "results/phaseA/s1_facts.json"
THREADS = 12                                       # <= 16 (spec); 12 on the shared machine
TOL_ENT = 1e-3                                     # checks (b), (c), nats
TOL_REPRO = 1e-12                                  # reproduction check
MS = EPI4 + (CHECK,)
SUBJ = 1                                           # row of the subject position in the [2, 4, N] arrays


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---- step 1: model quantities at the subject position -------------------------------
def model_quantities(fm, commit, threads=THREADS):
    """Per fact: subject position, entropy and top probability of the next-token distribution
    there, and the entropy at the final position — prompt and positions as in a4_measure.py."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from s0_measure import entropy
    from s1_measure import subject_span

    torch.set_num_threads(min(threads, 16))
    assert "bare_prompt" in fm.files, "expected the few-shot facts file (a4f_facts_model.npz)"
    templates = json.load(open(TEMPLATES))["templates"]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=commit)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=commit, dtype=torch.float32).eval()
    n = len(fm["ids"])
    pos_s, pos_f = np.zeros(n, np.int64), np.zeros(n, np.int64)
    ent_s, pmax_s, ent_f = np.zeros(n), np.zeros(n), np.zeros(n)
    log(f"{n} facts; {MODEL} at {commit}; float32 forward, float64 log_softmax; "
        f"threads {torch.get_num_threads()}")
    t0 = time.time()
    for i in range(n):
        prompt, subj = str(fm["prompt"][i]), str(fm["subj"][i]).strip()
        a = len(templates[str(fm["prop"][i])].split("{s}")[0])
        bare = str(fm["bare_prompt"][i])              # the subject inside the query line (the last line)
        assert prompt.endswith(bare) and prompt[: len(prompt) - len(bare)].endswith("\n")
        a += len(prompt) - len(bare)
        assert prompt[a : a + len(subj)] == subj
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor(enc["input_ids"])
        span = subject_span(enc["offset_mapping"], a, a + len(subj))
        ps, pf = span[-1], len(ids) - 1
        assert 0 < span[0] and ps < pf, f"subject at the edge of the prompt: {prompt!r}"
        with torch.no_grad():
            logits = model(input_ids=ids[None]).logits[0]
        lps, lpf = logits[ps].double().log_softmax(-1), logits[pf].double().log_softmax(-1)
        ent_s[i] = float(entropy(lps.exp(), lps))
        pmax_s[i] = float(lps.exp().max())
        ent_f[i] = float(entropy(lpf.exp(), lpf))
        pos_s[i], pos_f[i] = ps, pf
        if (i + 1) % 250 == 0:
            log(f"forward: {i + 1}/{n}, {time.time() - t0:.0f}s")
    log(f"forward pass done in {time.time() - t0:.0f}s")
    return pos_s, ent_s, pmax_s, ent_f


# ---- step 2: the S3 analysis of a4_analysis.py, restated with the model covariates passed in
class S3:
    def __init__(self, z, fm, informative):
        self.z = z
        self.rel = fm["rel"].astype(int)
        relations = [str(r) for r in fm["relations"]]
        self.mask = np.isin(self.rel, [relations.index(r) for r in informative])
        self.correct = fm["correct"].astype(np.float64)
        self.boot = FactBootstrap(self.rel, self.mask, N_BOOT, SEED)

    def rs(self, x):
        return rank_within(np.asarray(x, dtype=np.float64), self.rel, self.mask)

    def measures(self, pi, li):                    # as a4_analysis.main().measures
        z = self.z
        epi, tot = z["epi"][pi, li], z["tot"][pi, li]
        return {"U_epi": epi, "U_epi/U_tot": epi / tot, "D_h": z["d_h"][pi, li],
                "D_z": z["d_z"][pi, li], "raw_spread": z["raw_spread"][pi, li]}

    def cov_p(self, pi, li, model_covs):
        """Covariates P of a4_analysis.main().cov_sets, with the model's quantities given:
        K1, then model_covs (raw arrays, in order), then U_ale, leverage, s_est_norm."""
        z, rs = self.z, self.rs
        k1 = [rs(z["n_subj_tok"][pi]), rs(z["subj_logfreq_mean"][pi]), rs(z["subj_logfreq_min"][pi])]
        ale, lev = rs(z["ale"][pi, li]), rs(z["leverage"][pi, li])
        sen = rs(z["s_est_norm"][pi, li])
        cub = lambda cs: [t for c in cs for t in cubic(c)]
        return cub(k1 + [rs(c) for c in model_covs] + [ale, lev, sen])

    def run(self, model_covs, pi=SUBJ):            # as a4_analysis.main().run(correct, 1, "P", ...)
        out = {m: {} for m in MS}
        for li, l in enumerate(LAYERS):
            mv, cs = self.measures(pi, li), self.cov_p(pi, li, model_covs)
            t = self.rs(self.correct)
            for m in MS:
                out[m][str(l)] = self.boot.partial(self.rs(mv[m]), t, cs)
        labels = {m: label([tuple(out[m][str(l)]) for l in LAYERS], KNOWN) for m in MS}
        return out, labels


def table(title, out, labels):
    print(title)
    print(f"{'layer':>5}  " + "  ".join(f"{m:>22}" for m in MS))
    for l in LAYERS:
        print(f"{l:>5}  " + "  ".join(fmt(out[m][str(l)]) for m in MS))
    print("  labels: " + "; ".join(f"{m}: {labels[m]}" for m in MS) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", default="results/phaseA/a4f_measures.npz")
    ap.add_argument("--facts-model", default="results/phaseA/a4f_facts_model.npz")
    ap.add_argument("--gate", default="results/phaseA/a4f_gate.json")
    ap.add_argument("--a4f", default="results/phaseA/a4f.json", help="a4_analysis output (defective S3)")
    ap.add_argument("--log", default="results/phaseA/a4f_s3_fix.log")
    ap.add_argument("--json", default="results/phaseA/a4f_s3_fix.json")
    ap.add_argument("--out", default="results/phaseA/a4f_s3_model.npz")
    args = ap.parse_args()
    sys.stdout = Tee(args.log)
    t_start = time.time()

    sha = hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16]
    print(sha, flush=True)
    hashes = {"a4f_s3_fix": sha}
    for name in ("a4_analysis", "a4_measure", "a4f_gate"):
        hashes[name] = doc_hash(os.path.join(HERE, name + ".py"))
    print(f"docstring sha256[:16]: a4_analysis {hashes['a4_analysis']}  a4_measure "
          f"{hashes['a4_measure']}  a4f_gate {hashes['a4f_gate']}")
    a4_file = hashlib.sha256(open(os.path.join(HERE, "a4_analysis.py"), "rb").read()).hexdigest()
    print(f"a4_analysis.py whole-file sha256: {a4_file}")
    print(f"inputs: {args.measures}, {args.facts_model}, {args.gate}, defective S3 from {args.a4f}")

    z, fm = np.load(args.measures), np.load(args.facts_model)
    gate, a4f = json.load(open(args.gate)), json.load(open(args.a4f))
    ids = fm["ids"]
    assert np.array_equal(z["ids"], ids), "measures and facts: facts differ"
    assert tuple(int(l) for l in z["layers"]) == LAYERS
    assert tuple(str(p) for p in z["positions"]) == POSITIONS and POSITIONS[SUBJ] == "subject"
    informative = list(gate["informative_relations"])
    assert a4f["informative_relations"] == informative
    n = len(ids)

    # ---- step 1 ------------------------------------------------------------------------
    print("\nSTEP 1 — model quantities at the subject position")
    pos_s, ent_s, pmax_s, ent_f = model_quantities(fm, gate["commit"])
    chk = {}
    chk["a_pos_mismatches"] = int((pos_s != z["pos_index"][SUBJ]).sum())
    chk["b_final_ent_max_abs_diff"] = float(np.abs(ent_f - fm["model_ent"]).max())
    chk["c_subject_ent_max_abs_diff_per_layer"] = {
        str(l): float(np.abs(ent_s - (z["s_ce"][SUBJ, li] - z["s_kl"][SUBJ, li])).max())
        for li, l in enumerate(LAYERS)}
    c_max = max(chk["c_subject_ent_max_abs_diff_per_layer"].values())
    print(f"check (a) subject position == pos_index[1]: mismatches {chk['a_pos_mismatches']} of {n}")
    print(f"check (b) final-position entropy vs fm['model_ent']: max |Δ| = "
          f"{chk['b_final_ent_max_abs_diff']:.3e} nats (tol {TOL_ENT:g})")
    print("check (c) subject-position entropy vs s_ce[1,l] - s_kl[1,l]: max |Δ| per layer "
          + ", ".join(f"{l}: {v:.3e}" for l, v in chk["c_subject_ent_max_abs_diff_per_layer"].items())
          + f" (tol {TOL_ENT:g})")
    assert chk["a_pos_mismatches"] == 0, "check (a) failed"
    assert chk["b_final_ent_max_abs_diff"] < TOL_ENT, "check (b) failed"
    assert c_max < TOL_ENT, "check (c) failed"
    print("checks (a), (b), (c): PASS")
    np.savez_compressed(args.out, ids=ids, ent_subject=ent_s, pmax_subject=pmax_s,
                        ent_final_recomputed=ent_f)
    print(f"written {args.out}")
    print(f"subject position: entropy mean {ent_s.mean():.3f} nats, top probability mean "
          f"{pmax_s.mean():.3f}; final position (fm): entropy mean {fm['model_ent'].mean():.3f}, "
          f"top probability mean {fm['model_pmax'].mean():.3f}")

    # ---- step 2 ------------------------------------------------------------------------
    s3 = S3(z, fm, informative)
    mask = s3.mask
    print(f"\nSTEP 2 — S3 of a4_analysis.py: subject position, label `correct`, informative relations "
          f"({len(informative)}), facts used {int(mask.sum())}, correct {int(s3.correct[mask].sum())}; "
          f"{N_BOOT} within-relation resamples, seed {SEED}. * = interval excludes zero\n")
    sp_ent = float(np.corrcoef(s3.rs(ent_s)[mask], s3.rs(fm["model_ent"])[mask])[0, 1])
    sp_pmax = float(np.corrcoef(s3.rs(pmax_s)[mask], s3.rs(fm["model_pmax"])[mask])[0, 1])
    print(f"pooled within-relation rank correlation, subject vs final position: entropy {sp_ent:+.3f}, "
          f"top probability {sp_pmax:+.3f}\n")

    old = a4f["results"]["secondary"]["S3"]
    rep, rep_lb = s3.run([fm["model_ent"], fm["model_pmax"]])
    diffs = [abs(a - b) for m in MS for l in LAYERS for a, b in zip(rep[m][str(l)], old["rho"][m][str(l)])]
    rep_max = max(diffs)
    rep_ok = rep_max <= TOL_REPRO and rep_lb == old["labels"]
    print(f"REPRODUCTION CHECK — final-position model quantities: max |Δ| over rho and intervals vs "
          f"{args.a4f} S3 = {rep_max:.3e} (tol {TOL_REPRO:g}); labels equal: {rep_lb == old['labels']}"
          f" -> {'PASS' if rep_ok else 'FAIL'}\n")
    assert rep_ok, "reproduction check failed"

    cor, cor_lb = s3.run([ent_s, pmax_s])
    v = verdict(cor_lb)
    table("S3 CORRECTED — subject position, covariates P with the SUBJECT-position model entropy and "
          "top probability", cor, cor_lb)
    table(f"S3 DEFECTIVE (as in {args.a4f}) — subject position, covariates P with the FINAL-position "
          "model entropy and top probability", old["rho"], old["labels"])
    print(f"{'measure':<14} {'defective S3 label':<26} {'corrected S3 label':<26}")
    for m in MS:
        print(f"{m:<14} {old['labels'][m]:<26} {cor_lb[m]:<26}")
    print(f"\nverdict() of a4_analysis on the corrected labels (DESCRIPTIVE — S3 is a secondary and "
          f"has no registered verdict): {v}\n")

    both, both_lb = s3.run([fm["model_ent"], fm["model_pmax"], ent_s, pmax_s])
    table("SECONDARY, DESCRIPTIVE — subject position, covariates P with BOTH positions' model entropy "
          "and top probability (final, then subject)", both, both_lb)

    all_nothing = all(cor_lb[m] == KNOWN[4] for m in MS)
    if all_nothing:
        reading = ("the subject position, with its own model quantities held fixed, shows no measure "
                   "meeting the registered criterion; S3's earlier reading stands, now for the right reason")
    else:
        found = "; ".join(f"{m}: {cor_lb[m]}" for m in MS if cor_lb[m] != KNOWN[4])
        reading = (f"secondary finding at the subject position of pythia-1.4b with few-shot prompts "
                   f"({found}); it does not change the primary verdict (NOTHING) and makes no claim "
                   f"beyond that position, model, fact set and set of demonstrations")
    print(f"READING (registered): every label \"nothing\": {all_nothing}. {reading}")
    print("The corrected S3 replaces the defective one in every document.")
    runtime = time.time() - t_start
    print(f"\nruntime {runtime:.0f}s")

    with open(args.json, "w") as fh:
        json.dump(a4_analysis.no_nan(dict(
            docstring_sha256=hashes, a4_analysis_file_sha256=a4_file, model=MODEL,
            commit=gate["commit"], informative_relations=informative, n_facts=n,
            n_used=int(mask.sum()), layers=list(LAYERS), boot=N_BOOT, seed=SEED,
            checks=dict(**chk, tol=TOL_ENT, passed=True),
            reproduction=dict(max_abs_diff=rep_max, tol=TOL_REPRO, labels_equal=rep_lb == old["labels"],
                              passed=rep_ok),
            rank_corr_subject_vs_final=dict(entropy=sp_ent, pmax=sp_pmax),
            s3_corrected=dict(rho=cor, labels=cor_lb, verdict_descriptive=v),
            s3_defective=dict(rho=old["rho"], labels=old["labels"]),
            s3_both_positions_descriptive=dict(rho=both, labels=both_lb),
            all_nothing=all_nothing, reading=reading, runtime_s=runtime)), fh, indent=1)
    print(f"written {args.json}, {args.log}")


if __name__ == "__main__":
    main()
