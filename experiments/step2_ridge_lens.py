"""Step 2 — ridge lens from streamed statistics (gate G0), plus the chunk
statistics and bootstrap ensembles that Steps 3-4 use.

Stages, each resumable:

  1. Chunked sufficient statistics XtX / XtR over ``--stats-tokens`` of the
     corpus, one set of files per chunk in <out>/stats/.
  2. Fit the all-data ridge lens and the bootstrap ensembles.
  3. G0: held-out perplexity per layer, ridge lens vs logit lens.

G0 passes if (a) ridge-lens perplexity falls monotonically with depth and
(b) the ridge lens beats the logit lens at every layer.

Activations are never written to disk (D-04). See docs/09-getting-started.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bayeslens.provenance import pinned_revision, validate_lens_revision, bind_cache, tree_sha256
from pathlib import Path

from bayeslens.corpus import HELDOUT_DOCS, doc_order, windows_from_docs
from bayeslens.hooks import ResidualTap, lens_parts
from bayeslens.lens.ensemble import fit_ensemble, ridge_solve
from bayeslens.stats import (ChunkAccumulator, ChunkStore, chunk_done, layer_medians, save_chunk,
                             sink_mask)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def batches(windows: torch.Tensor, size: int):
    for i in range(0, len(windows), size):
        yield windows[i : i + size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--revision", default=None, help="Immutable model/tokenizer commit (410M defaults to verified historical revision)")
    ap.add_argument("--dataset", default="NeelNanda/pile-10k")
    ap.add_argument("--device", default="cpu", help="cpu (default, polite) or cuda")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default="results/phaseA")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--stats-tokens", type=int, default=2_000_000)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--k", type=int, default=16, help="ensemble members")
    ap.add_argument("--member-chunks", type=int, nargs="+", default=[32, 2],
                    help="chunks drawn per member; one ensemble is saved per value")
    ap.add_argument("--lam-rel", type=float, default=1e-3)
    ap.add_argument("--eval-windows", type=int, default=128)
    ap.add_argument("--eval-positions", type=int, default=128, help="positions sampled per window")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        from bayeslens.guard import preflight
        preflight(need_gpu_gib=8)

    stats_dir = os.path.join(args.out, "stats")
    os.makedirs(stats_dir, exist_ok=True)

    log(f"loading {args.model} on {args.device}")
    tok = AutoTokenizer.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision))
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision), dtype=torch.float32)
    model.to(args.device).eval()
    blocks, ln, unembed = lens_parts(model)
    n_layers, d = len(blocks), model.config.hidden_size
    revision = getattr(model.config, "_commit_hash", None)

    from datasets import load_dataset
    texts = load_dataset(args.dataset, split="train")["text"]
    order = doc_order(len(texts), seed=args.seed)
    front = [texts[i] for i in order[:-HELDOUT_DOCS]]
    back = [texts[i] for i in order[-HELDOUT_DOCS:]]
    stats_w, docs_used = windows_from_docs(tok, front, args.ctx, args.stats_tokens)
    eval_w, eval_docs = windows_from_docs(tok, back, args.ctx, args.eval_windows * args.ctx)
    log(f"corpus: {docs_used} docs -> {len(stats_w)} stats windows; "
        f"held-out: {eval_docs} docs -> {len(eval_w)} eval windows")

    def residuals(ids):
        with torch.no_grad(), ResidualTap(model) as tap:
            model.gpt_neox(input_ids=ids.to(args.device))
            return tap.stacked().cpu()                                  # [L+1, B, T, d]

    cache_identity = dict(model=args.model, revision=revision, dataset=args.dataset,
                          windows_sha256=__import__("hashlib").sha256(stats_w.numpy().tobytes()).hexdigest(),
                          ctx=args.ctx, chunks=args.chunks, seed=args.seed, batch=args.batch,
                          sink_ratio=5.0, source_sha256=tree_sha256(Path(__file__).resolve().parents[1] / "src"),
                          experiments_sha256=tree_sha256(Path(__file__).resolve().parent))
    bind_cache(stats_dir, cache_identity)

    # ---- 0. sink-filter calibration ----------------------------------------
    calib_path = os.path.join(stats_dir, "calib.npz")
    if os.path.exists(calib_path):
        medians = torch.from_numpy(np.load(calib_path)["medians"])
    else:
        medians = layer_medians(residuals(stats_w[: args.batch]))
        np.savez(calib_path, medians=medians.numpy())

    # ---- 1. chunked statistics ---------------------------------------------
    wpc = len(stats_w) // args.chunks
    total = ChunkAccumulator(n_layers, d)              # float64 running total of this run
    t0, done_now, seen, kept = time.time(), 0, 0, 0
    for c in range(args.chunks):
        if chunk_done(stats_dir, c):
            continue
        acc = ChunkAccumulator(n_layers, d)
        for b in batches(stats_w[c * wpc : (c + 1) * wpc], args.batch):
            h = residuals(b)
            keep = ~sink_mask(h, medians)
            acc.add(h[:, keep])
            seen += keep.numel(); kept += int(keep.sum())
        save_chunk(acc, stats_dir, c)
        total.add_(acc)
        done_now += 1
        rate = (time.time() - t0) / done_now
        todo = sum(not chunk_done(stats_dir, j) for j in range(c + 1, args.chunks))
        log(f"chunk {c + 1}/{args.chunks}: {acc.n} tokens, {rate:.0f}s/chunk, "
            f"~{rate * todo / 60:.0f} min left")
    if seen:
        log(f"sink tokens dropped: {100 * (1 - kept / seen):.2f}%")

    # ---- 2. fit lenses ------------------------------------------------------
    store = ChunkStore(stats_dir)
    meta = dict(model=args.model, revision=revision, dataset=args.dataset, ctx=args.ctx,
                docs_used=int(docs_used), heldout_docs=HELDOUT_DOCS, doc_order_seed=args.seed,
                torch=torch.__version__)
    lens = None
    for m in args.member_chunks:
        t0 = time.time()
        ens = fit_ensemble(store, medians, k=args.k, member_chunks=m, lam_rel=args.lam_rel,
                           seed=args.seed, meta=meta)
        path = os.path.join(args.out, f"lens_K{args.k}_m{m}_seed{args.seed}.pt")
        ens.save(path)
        log(f"ensemble saved: {path}  (K={args.k}, {m} of {store.n_chunks} chunks per member, "
            f"~{ens.meta['tokens_per_member'] / 1e3:.0f}k tokens each, fit {time.time() - t0:.0f}s)")
        lens = lens or ens

    # Storage check: all-data lens from the float64 running total vs from the float32 chunks.
    storage_err = None
    if done_now == args.chunks:
        worst = 0.0
        for l in (0, n_layers // 2, n_layers - 1):
            ref = ridge_solve(total.xtx[l], total.xtr[l], args.lam_rel)
            worst = max(worst, float((ref - lens.w_all[l]).norm() / ref.norm()))
        storage_err = worst
        log(f"float32 chunk storage vs float64 total: relative difference in the lens ≤ {worst:.1e}")
    del total

    # ---- 3. G0: held-out perplexity per layer ------------------------------
    lens32 = lens.to(dtype=torch.float32, device=args.device)
    gen = torch.Generator().manual_seed(args.seed)
    ce = torch.zeros(2, n_layers, dtype=torch.float64)      # [ridge, logit] x layer
    kl = torch.zeros(2, n_layers, dtype=torch.float64)
    ce_model, n_pos = 0.0, 0
    t0 = time.time()
    for b in batches(eval_w, 8):
        with torch.no_grad(), ResidualTap(model) as tap:
            logits = model(input_ids=b.to(args.device)).logits
            h = tap.stacked()
        keep = ~sink_mask(h.cpu(), medians)
        keep[:, -1] = False                                  # no next token to score
        idx = keep.nonzero()
        idx = idx[torch.randperm(len(idx), generator=gen)[: args.eval_positions * len(b)]]
        bi, ti = idx[:, 0], idx[:, 1]
        target = b[bi, ti + 1].to(args.device)
        with torch.no_grad():
            logp_model = logits[bi, ti].log_softmax(-1)
            ce_model += float(-logp_model.gather(1, target[:, None]).sum())
            p_model = logp_model.exp()
            for l in range(n_layers):
                hl = h[l][bi, ti]
                for j, est in enumerate((lens32.predict_point(hl, l), hl)):
                    logp = unembed(ln(est)).log_softmax(-1)
                    ce[j, l] += float(-logp.gather(1, target[:, None]).sum())
                    kl[j, l] += float((p_model * (logp_model - logp)).sum())
        n_pos += len(idx)
    ce, kl, ce_model = ce / n_pos, kl / n_pos, ce_model / n_pos
    ppl = ce.exp()
    log(f"G0 evaluated on {n_pos} held-out positions in {time.time() - t0:.0f}s")

    print(f"\n{'layer':>5} {'ppl logit lens':>15} {'ppl ridge lens':>15} "
          f"{'KL logit':>9} {'KL ridge':>9}")
    for l in range(n_layers):
        print(f"{l:>5} {ppl[1, l]:>15.1f} {ppl[0, l]:>15.1f} {kl[1, l]:>9.3f} {kl[0, l]:>9.3f}")
    print(f"{n_layers:>5} {'(model)':>15} {math.exp(ce_model):>15.1f}")

    ridge = ppl[0].tolist()
    rises = [(l, ridge[l - 1], ridge[l]) for l in range(1, n_layers) if ridge[l] > ridge[l - 1]]
    beats = [l for l in range(n_layers) if ppl[0, l] < ppl[1, l]]
    mono, better = not rises, len(beats) == n_layers
    print(f"\nG0 (a) ridge perplexity falls monotonically with depth: {'PASS' if mono else 'FAIL'}")
    for l, a, b_ in rises:
        print(f"       rises at layer {l}: {a:.1f} -> {b_:.1f}")
    print(f"G0 (b) ridge lens beats logit lens at every layer: {'PASS' if better else 'FAIL'}"
          f"  ({len(beats)}/{n_layers} layers)")

    with open(os.path.join(args.out, "g0.json"), "w") as f:
        json.dump(dict(args=vars(args), meta=meta, n_positions=n_pos,
                       ppl_ridge=ridge, ppl_logit=ppl[1].tolist(),
                       kl_ridge=kl[0].tolist(), kl_logit=kl[1].tolist(),
                       ppl_model=math.exp(ce_model), pass_monotone=mono, pass_beats_logit=better,
                       tokens_stats=int(store.n.sum()), storage_rel_err=storage_err), f, indent=1)
    log("done")


if __name__ == "__main__":
    main()
