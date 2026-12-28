"""A4, step 1a — a K=16 bootstrap ridge-lens ensemble for pythia-1.4b at four layers.

SPEC — fixed 2026-11-15 before pythia-1.4b was downloaded or run. The implementer must not
edit this docstring and must run the real fit once. Run ONLY if results/phaseA/a4_gate.json
says PASS. The script prints, as its first line, hashlib.sha256(__doc__.encode("utf-8"))
.hexdigest()[:16].

Construction: identical to the pythia-410m lens of experiments/step2_ridge_lens.py and
src/bayeslens/lens/ensemble.py unless stated here. Reuse that code; do not re-implement it.
  - Model EleutherAI/pythia-1.4b at the commit recorded by a4_gate.py; CPU only, float32
    forward, statistics in float64, torch threads <= 16, `nice -n 10`. No GPU.
  - Residual states read with forward hooks (decision D-19), never output_hidden_states.
  - Layers: l in {8, 12, 16, 20} only (residual after block l); target h_24, the final state
    before the final LayerNorm. Form ĥ = h_l + [h_l, 1]·W_l, ridge with lam_rel = 1e-3, no
    penalty on the intercept, exactly as ridge_solve.
  - Text: the same fitting documents, windows and chunks as the 410m lens (NeelNanda/pile-10k,
    seeded document order, 1,793 documents, ctx 512, 32 chunks, the first 3,904 windows). The
    tokenizer is the same, so the windows must be identical; assert it on the first window.
  - Sink positions: the rule of src/bayeslens/stats.py (position 0, and any position whose
    norm exceeds 5x the layer median at any block output before the last), with the medians
    recomputed for pythia-1.4b from the first batch, as step2 does. Report the share excluded.
  - Ensemble: K = 16, member_chunks = 32, seed 0, the bootstrap draw of fit_ensemble, so the
    counts per member are identical to the 410m ensemble; assert equality against the counts
    regenerated for the 410m lens's meta. Plus the all-data translator (w_all).

Disk (the project is capped at 15.0 GiB and stands at about 13.35 GiB):
  - NO per-chunk statistics are written inside the project directory. Keep them in RAM (float32
    is fine for storage; accumulate and solve in float64), or in the session scratch directory
    outside the project, deleted after the solve. Peak RSS must stay below 40 GiB.
  - Saved: results/phaseA/lens14b_K16_seed0.pt (members and w_all for the four layers, float32,
    with meta including the model commit, layers, counts, sink share) and
    results/phaseA/lens14b_lev.pt (for each layer, G_l = (X̃ᵀX̃ + Λ)⁻¹ from the all-data
    statistics, float32, for leverage x̃ᵀG_l x̃ as in s1_measure.py).
  - Before writing, compute project size plus the bytes to be written; if above 15.0 GiB, stop
    without writing and report.

Check (registered; a precondition, not a result). On the 128 held-out windows used for the
410m G0 (the back of the seeded document order), excluding sink positions, compute at each of
the four layers the mean KL(model ‖ reading) for the logit lens, the all-data translator and
the ensemble mean. PASS if the all-data translator's mean KL is below the logit lens's at all
four layers. If it fails, stop A4 and report. Also report the members' median U_epi per layer.

Timing: time the first chunk and print an estimate of the total. Outputs:
results/phaseA/a4_fit.log, the two .pt files, results/phaseA/a4_fit.json (check, timings,
sizes).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bayeslens.corpus import HELDOUT_DOCS, doc_order, windows_from_docs
from bayeslens.hooks import ResidualTap, lens_parts
from bayeslens.lens.ensemble import LensEnsemble, fit_ensemble, ridge_solve
from bayeslens.probe import Decoder
from bayeslens.provenance import create_owned_scratch, remove_owned_scratch
from bayeslens.stats import (ChunkAccumulator, ChunkStore, chunk_done, layer_medians, save_chunk,
                             sink_mask)
from s0_measure import read_layer

MODEL = "EleutherAI/pythia-1.4b"
DATASET = "NeelNanda/pile-10k"
LAYERS = [8, 12, 16, 20]
REF_LENS = "results/phaseA/lens_K16_m32_seed0.pt"
GATE = "results/phaseA/a4_gate.json"
OUT_LENS = "revision_results/training/lens14b_K16_seed0.pt"
OUT_LEV = "revision_results/training/lens14b_lev.pt"
PROJECT = str(Path(__file__).resolve().parents[1])
CAP = 15.0 * 2 ** 30
CTX, STATS_TOKENS, CHUNKS, BATCH = 512, 2_000_000, 32, 16
K, MEMBER_CHUNKS, LAM_REL, SEED = 16, 32, 1e-3, 0
EVAL_WINDOWS, EVAL_POSITIONS, EVAL_BATCH, DEC_BATCH = 128, 128, 8, 64


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def bootstrap_counts(n_chunks, m, k, seed):
    """The draw of fit_ensemble (src/bayeslens/lens/ensemble.py), regenerated.  [K, C]."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_chunks, size=m), minlength=n_chunks)
                     for _ in range(k)])


def project_bytes():
    return int(subprocess.run(["du", "-sb", PROJECT], capture_output=True, text=True,
                              check=True).stdout.split()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--scratch", required=True, help="parent directory outside the project; a task-owned child is created for chunk stats")
    ap.add_argument("--log", default="revision_results/training/a4_fit.log")
    ap.add_argument("--json", default="revision_results/training/a4_fit.json")
    ap.add_argument("--gate", default=GATE, help="gate JSON that must say PASS (A4f: a4f_gate.json)")
    args = ap.parse_args()
    if Path(args.scratch).resolve().is_relative_to(Path(PROJECT)):
        raise ValueError("Choose a scratch parent outside the project")
    for target in (args.log,args.json,OUT_LEV,OUT_LENS):
        if Path(target).exists():
            raise FileExistsError(target)
        Path(target).parent.mkdir(parents=True,exist_ok=True)
    sys.stdout = Tee(args.log)
    print(hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16], flush=True)
    torch.set_num_threads(min(args.threads, 16))
    t_start = time.time()

    gate = json.load(open(args.gate))
    if gate.get("gate") != "PASS":
        raise ValueError(f"{args.gate} did not pass the gate")
    commit = gate["commit"]
    if commit != "fedc38a16eea3bd36a96b906d78d11d2ce18ed79" or commit != json.loads(Path(GATE).read_text())["commit"]:
        raise ValueError("Unverified Pythia-1.4B revision in gate records")
    log(f"gate {args.gate}: {gate['gate']}, commit {commit}")

    ref = LensEnsemble.load(REF_LENS, dtype=torch.float32)
    ref_meta = dict(ref.meta)
    del ref
    ref_counts = bootstrap_counts(ref_meta["n_chunks"], ref_meta["member_chunks"], ref_meta["k"],
                                  ref_meta["seed"])

    log(f"loading {MODEL} at {commit}, CPU float32, {torch.get_num_threads()} threads")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=commit)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=commit, dtype=torch.float32).eval()
    blocks, _, _ = lens_parts(model)
    n_blocks, d = len(blocks), model.config.hidden_size
    assert n_blocks == 24 and d == 2048, (n_blocks, d)
    rows = LAYERS + [n_blocks]                                         # h_8, h_12, h_16, h_20, h_24

    # ---- text: the windows of the 410m lens ----------------------------------------
    from datasets import load_dataset
    texts = load_dataset(DATASET, split="train")["text"]
    order = doc_order(len(texts), seed=ref_meta["doc_order_seed"])
    front = [texts[i] for i in order[:-HELDOUT_DOCS]]
    back = [texts[i] for i in order[-HELDOUT_DOCS:]]
    stats_w, docs_used = windows_from_docs(tok, front, CTX, STATS_TOKENS)
    eval_w, eval_docs = windows_from_docs(tok, back, CTX, EVAL_WINDOWS * CTX)
    tok_ref = AutoTokenizer.from_pretrained(ref_meta["model"], revision=ref_meta["revision"])
    ref_w, ref_docs = windows_from_docs(tok_ref, front, CTX, STATS_TOKENS)
    assert torch.equal(stats_w[0], ref_w[0]), "first fitting window differs from the 410m lens's"
    all_same = bool(torch.equal(stats_w, ref_w))
    del ref_w
    assert docs_used == ref_meta["docs_used"], (docs_used, ref_meta["docs_used"])
    wpc = len(stats_w) // CHUNKS
    log(f"corpus: {docs_used} docs -> {len(stats_w)} windows, {CHUNKS} chunks of {wpc} "
        f"({CHUNKS * wpc} windows used); first window identical to the 410m tokenizer's: yes; "
        f"all windows identical: {all_same}; held-out: {eval_docs} docs -> {len(eval_w)} windows")

    def residuals(ids):
        with torch.no_grad(), ResidualTap(model) as tap:
            model.gpt_neox(input_ids=ids)
            return tap.stacked()                                       # [25, B, T, d]

    # ---- sink medians from the first batch, as step2 ----------------------------------
    medians = layer_medians(residuals(stats_w[:BATCH]))
    log("residual-norm medians (h_0 .. h_24): " + " ".join(f"{v:.2f}" for v in medians.tolist()))

    # ---- 1. chunk statistics (scratch, outside the project) --------------------------
    owned_scratch, scratch_token = create_owned_scratch(args.scratch)
    args.scratch = str(owned_scratch)
    total = ChunkAccumulator(len(LAYERS), d)
    seen = kept = 0
    t_chunks, chunk_times, done_now = time.time(), [], 0
    for c in range(CHUNKS):
        if chunk_done(args.scratch, c):
            continue
        tc = time.time()
        acc = ChunkAccumulator(len(LAYERS), d)
        for i in range(c * wpc, (c + 1) * wpc, BATCH):
            b = stats_w[i : min(i + BATCH, (c + 1) * wpc)]
            h = residuals(b)
            keep = ~sink_mask(h, medians)
            acc.add(h[rows][:, keep])
            seen += keep.numel(); kept += int(keep.sum())
            del h
        save_chunk(acc, args.scratch, c)
        total.add_(acc)
        del acc
        done_now += 1
        chunk_times.append(time.time() - tc)
        todo = sum(not chunk_done(args.scratch, j) for j in range(c + 1, CHUNKS))
        if done_now == 1:
            log(f"FIRST CHUNK: {chunk_times[0]:.0f}s; estimated total for {CHUNKS} chunks "
                f"{chunk_times[0] * CHUNKS / 3600:.2f} h")
        log(f"chunk {c + 1}/{CHUNKS}: {chunk_times[-1]:.0f}s, ~{np.mean(chunk_times) * todo / 60:.0f} "
            f"min left")
    sink_share = 1 - kept / seen if seen else None
    log(f"sink positions excluded: {100 * sink_share:.3f}%" if seen else "no chunks computed now")

    # ---- 2. ensemble -----------------------------------------------------------------
    store = ChunkStore(args.scratch)
    assert store.n_chunks == CHUNKS and store.n_layers == len(LAYERS)
    counts = bootstrap_counts(store.n_chunks, MEMBER_CHUNKS, K, SEED)
    assert np.array_equal(counts, ref_counts), "bootstrap counts differ from the 410m lens's"
    log("bootstrap counts per member identical to those regenerated for the 410m lens's meta: yes")
    meta = dict(model=MODEL, revision=commit, dataset=DATASET, ctx=CTX, docs_used=int(docs_used),
                heldout_docs=HELDOUT_DOCS, doc_order_seed=ref_meta["doc_order_seed"],
                torch=torch.__version__, layers=LAYERS,
                layer_index="lens index i reads h_{layers[i]}; target h_24 before the final LayerNorm",
                counts=counts.tolist(), chunk_tokens=store.n.tolist(), sink_share=sink_share,
                windows_used=CHUNKS * wpc)
    t0 = time.time()
    lens = fit_ensemble(store, medians, k=K, member_chunks=MEMBER_CHUNKS, lam_rel=LAM_REL,
                        seed=SEED, meta=meta)
    t_fit = time.time() - t0
    log(f"ensemble fitted in {t_fit:.0f}s: K={lens.k}, {lens.meta['tokens_total']} tokens")
    storage_err = None
    if done_now == CHUNKS:
        storage_err = max(float((ridge_solve(total.xtx[l], total.xtr[l], LAM_REL) - lens.w_all[l]).norm()
                                / lens.w_all[l].norm()) for l in range(len(LAYERS)))
        log(f"float32 chunk storage vs float64 total: relative difference in w_all <= {storage_err:.1e}")
    del total
    g = []
    for l in range(len(LAYERS)):                                       # as in s1_measure.py
        xtx = store.layer(l)[0].sum(0)
        reg = torch.zeros(d + 1, dtype=torch.float64)
        reg[:d] = LAM_REL * torch.diagonal(xtx)[:d].mean()
        g.append(torch.linalg.inv(xtx + torch.diag(reg)).to(torch.float32))
        del xtx
    g = torch.stack(g)

    # ---- 3. check on the 128 held-out windows of G0 ----------------------------------
    dec = Decoder(model)
    gen = torch.Generator().manual_seed(SEED)
    kl = {k: np.zeros(len(LAYERS)) for k in ("logit", "w_all", "ensemble")}
    epi = [[] for _ in LAYERS]
    n_pos, t0, first = 0, time.time(), True
    for w0 in range(0, len(eval_w), EVAL_BATCH):
        b = eval_w[w0 : w0 + EVAL_BATCH]
        with torch.no_grad(), ResidualTap(model) as tap:
            logits = model(input_ids=b).logits
            h = tap.stacked()
        keep = ~sink_mask(h, medians)
        keep[:, -1] = False                                            # as G0
        idx = keep.nonzero()
        idx = idx[torch.randperm(len(idx), generator=gen)[: EVAL_POSITIONS * len(b)]]
        bi, ti = idx[:, 0], idx[:, 1]
        y = b[bi, ti + 1]
        hs = h[rows][:, bi, ti].double()                               # [5, n, d]
        lpm_all = logits[bi, ti].double().log_softmax(-1)
        del h, logits
        for s in range(0, len(idx), DEC_BATCH):
            sl = slice(s, s + DEC_BATCH)
            lpm, pm = lpm_all[sl], lpm_all[sl].exp()
            klf = lambda lp: float((pm * (lpm - lp)).sum())
            for li in range(len(LAYERS)):
                hl = hs[li, sl]
                kl["logit"][li] += klf(dec.logp(hl))
                kl["w_all"][li] += klf(dec.logp(lens.predict_point(hl, li)))
                r = read_layer(lens, dec, hl, hs[-1, sl], lpm, y[sl], li, check=first)
                kl["ensemble"][li] += float(r["lens_kl"].sum())
                epi[li].append(r["epi"].numpy())
            first = False
        n_pos += len(idx)
    kl = {k: (v / n_pos).tolist() for k, v in kl.items()}
    epi_med = [float(np.median(np.concatenate(e))) for e in epi]
    t_check = time.time() - t0
    passed = all(kl["w_all"][li] < kl["logit"][li] for li in range(len(LAYERS)))
    print(f"\nCheck: {n_pos} held-out positions (128 windows of G0, sinks excluded), {t_check:.0f}s")
    print(f"{'layer':>5} {'KL logit lens':>14} {'KL w_all':>10} {'KL ensemble':>12} {'median U_epi':>13}")
    for li, l in enumerate(LAYERS):
        print(f"{l:>5} {kl['logit'][li]:>14.4f} {kl['w_all'][li]:>10.4f} {kl['ensemble'][li]:>12.4f} "
              f"{epi_med[li]:>13.3e}")
    print(f"CHECK (all-data translator below the logit lens at all four layers): "
          f"{'PASS' if passed else 'FAIL'}\n")

    # ---- 4. disk guard, then write ----------------------------------------------------
    n_lens = 4 * (lens.w_all.numel() + lens.w.numel() + lens.medians.numel())
    n_lev = 4 * g.numel()
    before = project_bytes()
    need = before + n_lens + n_lev + 2 ** 20
    log(f"project {before / 2 ** 30:.3f} GiB + to write {(n_lens + n_lev) / 2 ** 30:.3f} GiB = "
        f"{need / 2 ** 30:.3f} GiB (cap {CAP / 2 ** 30:.1f} GiB)")
    info = dict(docstring_sha256=hashlib.sha256(__doc__.encode("utf-8")).hexdigest()[:16],
                model=MODEL, commit=commit, gate=args.gate, layers=LAYERS, check=dict(
                    passed=bool(passed), n_positions=n_pos, kl_logit=kl["logit"], kl_w_all=kl["w_all"],
                    kl_ensemble=kl["ensemble"], median_u_epi=epi_med),
                sink_share=sink_share, storage_rel_err=storage_err, all_windows_identical=all_same,
                timings=dict(first_chunk_s=chunk_times[0] if chunk_times else None,
                             chunks_s=chunk_times, fit_s=t_fit, check_s=t_check,
                             total_s=time.time() - t_start),
                counts=counts.tolist(), project_bytes_before=before)
    if need > CAP:
        info.update(written=False, reason="disk guard")
        json.dump(info, open(args.json, "w"), indent=1)
        log("DISK GUARD: would exceed 15.0 GiB; nothing written")
        raise SystemExit(2)
    lens.save(OUT_LENS)
    torch.save(dict(layers=LAYERS, G=g, lam_rel=LAM_REL, revision=commit,
                    note="G_l = (XtX + Lambda)^-1 from all-data statistics; leverage x~^T G_l x~"),
               OUT_LEV)
    sizes = {p: os.path.getsize(p) for p in (OUT_LENS, OUT_LEV)}
    info.update(written=True, sizes=sizes, project_bytes_after=project_bytes())
    json.dump(info, open(args.json, "w"), indent=1)
    log(f"written {OUT_LENS} ({sizes[OUT_LENS] / 2 ** 30:.3f} GiB), {OUT_LEV} "
        f"({sizes[OUT_LEV] / 2 ** 20:.1f} MiB); project now {info['project_bytes_after'] / 2 ** 30:.3f} GiB")
    remove_owned_scratch(args.scratch, scratch_token)
    log(f"scratch statistics deleted: {args.scratch}; total {(time.time() - t_start) / 3600:.2f} h")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
