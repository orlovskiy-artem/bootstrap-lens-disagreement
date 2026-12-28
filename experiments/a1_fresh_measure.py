"""A1, confirmation on fresh text — measurement pass.

The usefulness test of 2026-11-11 (experiments/a1_utility.py, fourth log entry) passed its rule,
with two gaps the review named: the positions were the ones A1 had been found on, and the
baseline flag used the ensemble's own entropy, so it was not "what you would have without an
ensemble". This pass measures held-out text that no experiment has touched and adds the reading
of a single translator, so that experiments/a1_fresh_analysis.py can close both gaps.

SPEC — fixed 2026-11-11 before any of this text was run through the model. The implementer must
not edit this docstring. The script prints the sha256 of this docstring when it starts.
Model EleutherAI/pythia-410m, CPU only, lens results/phaseA/lens_K16_m32_seed0.pt unchanged,
activations held in memory only (D-04).

Text
----
The held-out stream of experiments/s0_measure.py: the last HELDOUT_DOCS documents of the seeded
document order, tokenised by windows_from_docs with ctx = 512 and no limit on the number of
windows (2,036 windows). G0 and S0 used windows 0-1151. This pass uses every window from 1152
to the end (884 windows). Document ids are the cumulative end-of-text count over the whole
stream, as in s0_measure.py, so they are comparable with the `doc` array of
results/phaseA/s0_measures.npz. A position is eligible only if its document id is greater than
the largest document id in s0_measures.npz (the document that straddles the boundary is
excluded), it is not a sink token (sink_mask, as in s0_measure.py), and it is not the last
position of its window.

Sampled positions: 24 per window (fewer if a window has fewer eligible positions), chosen as in
s0_measure.py with torch.randperm on a torch.Generator seeded with 1, windows in order, in
batches of 8 windows; the chosen positions of a window are sorted.

What is recorded
----------------
Lens layers 8-20 only (13 layers). For every sampled position and layer:
  ensemble   every quantity of s0_measure.read_layer for the K=16 ensemble (tot, ale, epi,
             epi_a, epi_b, d_h, d_z, e_h, lens_nll, lens_kl, top1_match, pmax), the leverage as in
             experiments/s0_leverage.py, and est_norm, raw_spread, raw_err, cos as in
             experiments/s5b_measure.py
  single     the reading of the single translator fitted on all the data,
             lens.predict_point(h_l, layer), decoded exactly as the members are
             (dec.unembed(dec.ln(estimate)), float64): its entropy s_ent; its top probability
             s_pmax; its margin s_margin = top probability minus second probability;
             s_kl = KL(model ‖ single reading); s_nll = −log p_single(next token);
             s_top1_match (its top token equals the model's top token); s_e_h, the relative error
             of its estimate of h_L; s_est_norm, the norm of that estimate
Per position: window, pos, doc, token, target (next token), the model's loss, output entropy
and top-1 correctness, and target_norm = ||h_L||.

Output: results/phaseA/a1_fresh_measures.npz, with layer-level arrays [13, N] and a `layers`
array; stdout to results/phaseA/a1_fresh.log. Options: --windows N (first N fresh windows only,
smoke test), --threads, --out.

The script must assert: every sampled window index is >= 1152; no sampled document id occurs in
s0_measures.npz; the float64 decoder agrees with the model head (as in s0_measure.py); for the
first batch, the ensemble quantities agree with decompose() (read_layer's own check).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bayeslens.provenance import pinned_revision, validate_lens_revision

from bayeslens.corpus import HELDOUT_DOCS, doc_order, windows_from_docs
from bayeslens.hooks import ResidualTap
from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.probe import Decoder
from bayeslens.stats import ChunkStore, sink_mask, with_intercept
from s0_measure import LAYER_KEYS, entropy, log, read_layer
from s5b_measure import EXTRA_KEYS, extras

MODEL = "EleutherAI/pythia-410m"
DATASET = "NeelNanda/pile-10k"
LENS = "results/phaseA/lens_K16_m32_seed0.pt"
STATS = "results/phaseA/stats"
S0 = "results/phaseA/s0_measures.npz"
CTX = 512
FIRST_FRESH = 1152            # G0 and S0 used windows 0-1151
NO_LIMIT = 10 ** 12           # n_tokens for windows_from_docs: the whole held-out stream
POSITIONS = 24                # sampled per window
SEED = 1
WINDOW_BATCH = 8
BATCH = 64                    # positions per decode batch
LENS_LAYERS = list(range(8, 21))
SINGLE_KEYS = ("s_ent", "s_pmax", "s_margin", "s_kl", "s_nll", "s_top1_match", "s_e_h", "s_est_norm")
KEYS = LAYER_KEYS + ("leverage",) + EXTRA_KEYS + SINGLE_KEYS


@torch.no_grad()
def read_single(lens, dec, h_l, h_last, logp_model, y, layer):
    """The single translator fitted on all the data, decoded as the members are.  [B, d] float64."""
    est = lens.predict_point(h_l, layer)                               # [B, d]
    lp = dec.unembed(dec.ln(est)).log_softmax(-1)                      # [B, V] float64
    p = lp.exp()
    top2 = p.topk(2, dim=-1).values
    return dict(
        s_ent=entropy(p, lp), s_pmax=top2[:, 0], s_margin=top2[:, 0] - top2[:, 1],
        s_kl=(logp_model.exp() * (logp_model - lp)).sum(-1),
        s_nll=-lp.gather(-1, y[:, None])[:, 0],
        s_top1_match=(lp.argmax(-1) == logp_model.argmax(-1)).double(),
        s_e_h=(est - h_last).norm(dim=-1) / h_last.norm(dim=-1),
        s_est_norm=est.norm(dim=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=None, help="first N fresh windows only (smoke test)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default="results/phaseA/a1_fresh_measures.npz")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    log(f"docstring sha256 {hashlib.sha256(__doc__.encode()).hexdigest()[:16]}")

    s0_doc = np.load(S0)["doc"]
    s0_docs, s0_max_doc = np.unique(s0_doc), int(s0_doc.max())

    tok = AutoTokenizer.from_pretrained(MODEL, revision=pinned_revision(MODEL))
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=pinned_revision(MODEL), dtype=torch.float32).eval()
    dec = Decoder(model)
    lens = LensEnsemble.load(LENS)
    validate_lens_revision(lens.meta, MODEL, pinned_revision(MODEL))
    n_layers = lens.n_layers                                           # h index of h_L
    keep_layers = LENS_LAYERS + [n_layers]                             # rows of h_all

    # ---- the whole held-out stream, document id of every token ---------------
    from datasets import load_dataset
    texts = load_dataset(DATASET, split="train")["text"]
    order = doc_order(len(texts), seed=lens.meta.get("doc_order_seed", 0))
    back = [texts[i] for i in order[-HELDOUT_DOCS:]]
    win, docs_used = windows_from_docs(tok, back, CTX, NO_LIMIT)
    flat = win.reshape(-1)
    doc_of = torch.cumsum((flat == tok.eos_token_id).long(), 0)
    doc_of = (doc_of - (flat == tok.eos_token_id).long()).view_as(win)   # EOT belongs to its doc
    end = len(win) if args.windows is None else min(len(win), FIRST_FRESH + args.windows)
    log(f"held-out stream: {len(win)} windows from {docs_used} documents; fresh windows "
        f"{FIRST_FRESH}-{end - 1} ({end - FIRST_FRESH}); largest S0 document id {s0_max_doc}")

    # ---- 1. forward pass; keep layers 8-20 and h_L at the sampled positions ---
    gen = torch.Generator().manual_seed(SEED)
    hs, meta_rows, t0 = [], [], time.time()
    seen = sinks = 0
    for w0 in range(FIRST_FRESH, end, WINDOW_BATCH):
        b = win[w0 : min(w0 + WINDOW_BATCH, end)]
        with torch.no_grad(), ResidualTap(model) as tap:
            logits = model(input_ids=b).logits
            h = tap.stacked()                                            # [L+1, B, T, d]
        keep = ~sink_mask(h, lens.medians.float())
        seen += keep[:, :-1].numel(); sinks += int((~keep[:, :-1]).sum())
        keep[:, -1] = False                                              # no next token to score
        keep &= doc_of[w0 : w0 + len(b)] > s0_max_doc                    # documents S0 never saw
        for i in range(len(b)):
            cand = keep[i].nonzero()[:, 0]
            ti = cand[torch.randperm(len(cand), generator=gen)[:POSITIONS]].sort().values
            if len(ti) == 0:
                continue
            hs.append(h[:, i, ti][keep_layers].clone())                  # [14, n_i, d]
            lp = logits[i, ti].double().log_softmax(-1)
            if not meta_rows:                                            # decoder == model head?
                err = float((dec.logp(h[-1, i, ti].double()) - lp).abs().max())
                assert err < 1e-3, f"float64 decoder disagrees with the model head: {err:.2e}"
                log(f"float64 decoder vs model head: max |Δ log p| = {err:.1e}")
            for t in ti.tolist():
                meta_rows.append((w0 + i, t, int(doc_of[w0 + i, t]), int(b[i, t]), int(b[i, t + 1])))
        del h, logits
        if ((w0 - FIRST_FRESH) // WINDOW_BATCH + 1) % 16 == 0:
            log(f"forward: {w0 + len(b) - FIRST_FRESH}/{end - FIRST_FRESH} windows, "
                f"{time.time() - t0:.0f}s")
    h_all = torch.cat(hs, dim=1)                                         # [14, N, d] float32
    del hs
    meta = np.array(meta_rows, dtype=np.int64)
    n = h_all.shape[1]
    window, doc = meta[:, 0], meta[:, 2]
    assert (window >= FIRST_FRESH).all(), "a sampled window index is below 1152"
    assert not np.isin(doc, s0_docs).any(), "a sampled document id occurs in s0_measures.npz"
    y_all = torch.from_numpy(meta[:, 4])
    log(f"forward pass: {end - FIRST_FRESH} windows ({len(np.unique(window))} with sampled "
        f"positions), {n} positions from {len(np.unique(doc))} documents (ids {doc.min()}-"
        f"{doc.max()}) in {time.time() - t0:.0f}s; sink positions: {100 * sinks / seen:.2f}%")

    # ---- model-level quantities -----------------------------------------------
    model_nll, model_ent, model_ok, target_norm = (torch.empty(n, dtype=torch.float64)
                                                   for _ in range(4))
    for s in range(0, n, BATCH):
        sl = slice(s, s + BATCH)
        h_last = h_all[-1, sl].double()
        lp = dec.logp(h_last)
        model_nll[sl] = -lp.gather(-1, y_all[sl, None])[:, 0]
        model_ent[sl] = entropy(lp.exp(), lp)
        model_ok[sl] = (lp.argmax(-1) == y_all[sl]).double()
        target_norm[sl] = h_last.norm(dim=-1)
    log(f"model on these positions: perplexity {float(model_nll.mean().exp()):.2f}, "
        f"top-1 accuracy {float(model_ok.mean()):.3f}, mean entropy {float(model_ent.mean()):.3f}")

    # ---- 2. per-layer: ensemble, leverage, extras, single translator ----------
    store = ChunkStore(STATS)
    lam_rel = lens.meta["lam_rel"]
    out = {k: np.full((len(LENS_LAYERS), n), np.nan) for k in KEYS}
    t0 = time.time()
    for li, layer in enumerate(LENS_LAYERS):
        xtx = store.layer(layer)[0].sum(0)                               # [d+1, d+1] float64
        d = xtx.shape[0] - 1
        reg = torch.zeros(d + 1, dtype=torch.float64)
        reg[:d] = lam_rel * torch.diagonal(xtx)[:d].mean()               # as in ridge_solve
        g = torch.linalg.inv(xtx + torch.diag(reg))
        del xtx
        rows = {k: [] for k in KEYS}
        for s in range(0, n, BATCH):
            sl = slice(s, s + BATCH)
            h_l, h_last = h_all[li, sl].double(), h_all[-1, sl].double()
            logp_model = dec.logp(h_last)
            r = read_layer(lens, dec, h_l, h_last, logp_model, y_all[sl], layer, check=(s == 0))
            r.update(extras(lens, h_l, h_last, layer))
            r.update(read_single(lens, dec, h_l, h_last, logp_model, y_all[sl], layer))
            x = with_intercept(h_l)
            r["leverage"] = torch.einsum("np,pq,nq->n", x, g, x)
            for k in KEYS:
                rows[k].append(r[k].numpy())
        for k in KEYS:
            out[k][li] = np.concatenate(rows[k])
        rate = (time.time() - t0) / (li + 1)
        log(f"layer {layer}: {rate:.0f}s/layer, ~{rate * (len(LENS_LAYERS) - li - 1) / 60:.0f} min left")
    assert all(np.isfinite(v).all() for v in out.values())

    np.savez_compressed(
        args.out, layers=np.array(LENS_LAYERS), window=window, pos=meta[:, 1], doc=doc,
        token=meta[:, 3], target=meta[:, 4], model_nll=model_nll.numpy(),
        model_ent=model_ent.numpy(), model_ok=model_ok.numpy(), target_norm=target_norm.numpy(),
        **{k: v.astype(np.float64) for k, v in out.items()},
        config=json.dumps(dict(model=MODEL, dataset=DATASET, lens=LENS, stats=STATS, ctx=CTX,
                               first_window=FIRST_FRESH, end_window=end, windows_total=len(win),
                               docs_heldout_used=docs_used, positions=POSITIONS, seed=SEED,
                               s0_max_doc=s0_max_doc, n=n, layers=LENS_LAYERS,
                               window_index="absolute index in the held-out stream",
                               lens_meta=lens.meta,
                               docstring_sha256=hashlib.sha256(__doc__.encode()).hexdigest()[:16])))
    log(f"written {args.out}")


if __name__ == "__main__":
    main()
