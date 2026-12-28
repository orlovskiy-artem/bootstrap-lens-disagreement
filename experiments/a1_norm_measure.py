"""A1, the norm and the objective — measurement pass on documents nothing has touched.

The sixth log entry of 2026-11-11 left two open questions: does the norm of a single
translator's estimate hold as a flag feature on new text with the baseline frozen first, and
does any of it depend on the translator being a ridge regression onto the final state. This
pass measures new text with both the ridge ensemble and the ensemble trained on the tuned-lens
objective (experiments/a1_norm_train.py), so that experiments/a1_norm_analysis.py can answer
both with rules fixed beforehand.

SPEC — fixed 2026-11-12 before any of this text was run through the model. The implementer must
not edit this docstring. The script prints the sha256 of this docstring when it starts.
Model EleutherAI/pythia-410m, CPU only, activations held in memory only (D-04).
Ridge lens results/phaseA/lens_K16_m32_seed0.pt, unchanged. KL lens
results/phaseA/kl_lens_K16_seed0.pt (layers 8, 14, 19).

Text
----
The fitting side of the seeded document order (front = order[:-HELDOUT_DOCS], 9,000 documents)
was used only up to lens.meta["docs_used"] = 1,793 documents: by the ridge fit, by the token
counts of token_counts_fit_docs.npy, and by a1_norm_train.py. No experiment has read the
documents after those. The test stream is
windows_from_docs(tok, [texts[i] for i in front[1793:]], 512, 884 · 512): 884 windows.
Document ids are the cumulative end-of-text count over this stream, as in a1_fresh_measure.py
(they are local to this stream). A position is eligible if it is not a sink token (sink_mask
with the ridge lens's medians) and not the last position of its window.
Sampled positions: 24 per window (fewer if a window has fewer eligible positions), chosen with
torch.randperm on a torch.Generator seeded with 4, windows in order, in batches of 8 windows;
the chosen positions of a window are sorted.

What is recorded
----------------
Ridge ensemble, layers 8-20 (arrays [13, N], names as in a1_fresh_measures.npz): everything
a1_fresh_measure.py records per layer, computed with the same functions (s0_measure.read_layer,
s5b_measure.extras, a1_fresh_measure.read_single, the leverage from results/phaseA/stats), plus
four new quantities:
  s_cnorm     norm of the single translator's estimate after its coordinate mean is subtracted
  s_cmean     that coordinate mean
  est_cnorm   the same centred norm for the mean of the members' estimates
  ln_spread   spread of the members after the final LayerNorm:
              sqrt( mean over members of ‖LN(est_k) − mean over members of LN(est_k)‖² )
KL ensemble, layers 8, 14, 19 (arrays [3, N], the same names with the prefix kl_): the same
quantities with the same functions, the layer argument being 0, 1, 2. The leverage is a
property of the state and is not repeated.
Per position, as in a1_fresh_measure.py: window, pos, doc, token, target, model_nll, model_ent,
model_ok, target_norm.

Output: results/phaseA/a1_norm_measures.npz with `layers` (8..20), `kl_layers` (8, 14, 19) and
a config string that records first_doc = 1793, the number of documents consumed, both lens
paths, the KL lens's meta and this docstring's hash; stdout to
results/phaseA/a1_norm_measure.log, which also gives per layer the mean KL of the single ridge
translator and, at layers 8, 14, 19, of the single KL translator.
Options: --windows N (first N windows only, smoke test), --threads, --out, --kl-lens.

The script must assert: the dataset indices of the documents consumed are disjoint from
order[:1793] and from order[-HELDOUT_DOCS:]; the float64 decoder agrees with the model head (as
in s0_measure.py); read_layer's own check against decompose() on the first batch of every layer
for both ensembles; D_h equals raw_spread / est_norm to 1e-9 relative for both ensembles; every
stored value is finite.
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

from a1_fresh_measure import KEYS, read_single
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
KL_LENS = "results/phaseA/kl_lens_K16_seed0.pt"
STATS = "results/phaseA/stats"
CTX = 512
FIRST_DOC = 1793              # lens.meta["docs_used"]: the fitting side was read up to here
N_WINDOWS = 884
POSITIONS = 24
SEED = 4
WINDOW_BATCH = 8
BATCH = 64
LENS_LAYERS = list(range(8, 21))
KL_LAYERS = [8, 14, 19]
NEW_KEYS = ("s_cnorm", "s_cmean", "est_cnorm", "ln_spread")
KL_KEYS = LAYER_KEYS + EXTRA_KEYS + tuple(k for k in KEYS if k.startswith("s_")) + NEW_KEYS


@torch.no_grad()
def new_quantities(lens, dec, h_l, layer):
    """s_cnorm, s_cmean, est_cnorm, ln_spread.  h_l [B, d] float64."""
    est = lens.predict_point(h_l, layer)
    s_cmean = est.mean(-1)
    s_cnorm = (est - s_cmean[:, None]).norm(dim=-1)
    members = lens.predict_members(h_l, layer)                         # [K, B, d]
    mean = members.mean(0)
    est_cnorm = (mean - mean.mean(-1, keepdim=True)).norm(dim=-1)
    ln = dec.ln(members)                                               # the model's final LayerNorm
    ln_spread = (ln - ln.mean(0)).pow(2).sum(-1).mean(0).sqrt()
    return dict(s_cnorm=s_cnorm, s_cmean=s_cmean, est_cnorm=est_cnorm, ln_spread=ln_spread)


def measure_layer(lens, dec, h_l_all, h_last_all, y_all, layer, keys, leverage_g=None):
    n = h_l_all.shape[0]
    rows = {k: [] for k in keys}
    worst_dh = 0.0
    for s in range(0, n, BATCH):
        sl = slice(s, s + BATCH)
        h_l, h_last = h_l_all[sl].double(), h_last_all[sl].double()
        logp_model = dec.logp(h_last)
        r = read_layer(lens, dec, h_l, h_last, logp_model, y_all[sl], layer, check=(s == 0))
        r.update(extras(lens, h_l, h_last, layer))
        r.update(read_single(lens, dec, h_l, h_last, logp_model, y_all[sl], layer))
        r.update(new_quantities(lens, dec, h_l, layer))
        if leverage_g is not None:
            x = with_intercept(h_l)
            r["leverage"] = torch.einsum("np,pq,nq->n", x, leverage_g, x)
        rel = float(((r["d_h"] - r["raw_spread"] / r["est_norm"]).abs() / r["d_h"].abs()).max())
        assert rel < 1e-9, f"D_h != raw_spread / est_norm at layer {layer}: {rel:.2e}"
        worst_dh = max(worst_dh, rel)
        for k in keys:
            rows[k].append(r[k].numpy())
    return {k: np.concatenate(rows[k]) for k in keys}, worst_dh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=None, help="first N windows only (smoke test)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default="results/phaseA/a1_norm_measures.npz")
    ap.add_argument("--kl-lens", default=KL_LENS)
    args = ap.parse_args()
    torch.set_num_threads(min(args.threads, 16))
    doc_hash = hashlib.sha256(__doc__.encode()).hexdigest()[:16]
    log(f"docstring sha256 {doc_hash}")

    tok = AutoTokenizer.from_pretrained(MODEL, revision=pinned_revision(MODEL))
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=pinned_revision(MODEL), dtype=torch.float32).eval()
    dec = Decoder(model)
    lens = LensEnsemble.load(LENS)
    validate_lens_revision(lens.meta, MODEL, pinned_revision(MODEL))
    kl_lens = LensEnsemble.load(args.kl_lens)
    validate_lens_revision(kl_lens.meta, MODEL, pinned_revision(MODEL))
    assert lens.meta["docs_used"] == FIRST_DOC
    assert list(kl_lens.meta["layers"]) == KL_LAYERS and kl_lens.n_layers == 3 and kl_lens.k == 16
    n_layers = lens.n_layers
    keep_layers = LENS_LAYERS + [n_layers]                             # rows of h_all

    # ---- the test stream: the fitting side after the first 1,793 documents
    from datasets import load_dataset
    texts = load_dataset(DATASET, split="train")["text"]
    order = doc_order(len(texts), seed=lens.meta.get("doc_order_seed", 0))
    front = order[:-HELDOUT_DOCS]
    win, docs_used = windows_from_docs(tok, [texts[i] for i in front[FIRST_DOC:]], CTX, N_WINDOWS * CTX)
    assert len(win) == N_WINDOWS, len(win)
    consumed = front[FIRST_DOC : FIRST_DOC + docs_used]
    assert not np.isin(consumed, order[:FIRST_DOC]).any(), "a consumed document was used for fitting"
    assert not np.isin(consumed, order[-HELDOUT_DOCS:]).any(), "a consumed document is held out"
    flat = win.reshape(-1)
    doc_of = torch.cumsum((flat == tok.eos_token_id).long(), 0)
    doc_of = (doc_of - (flat == tok.eos_token_id).long()).view_as(win)   # EOT belongs to its doc
    end = N_WINDOWS if args.windows is None else min(N_WINDOWS, args.windows)
    log(f"test stream: {len(win)} windows from {docs_used} documents (front[{FIRST_DOC}:"
        f"{FIRST_DOC + docs_used}]); using windows 0-{end - 1}")

    # ---- 1. forward pass; keep layers 8-20 and h_L at the sampled positions
    gen = torch.Generator().manual_seed(SEED)
    hs, meta_rows, t0 = [], [], time.time()
    seen = sinks = 0
    for w0 in range(0, end, WINDOW_BATCH):
        b = win[w0 : min(w0 + WINDOW_BATCH, end)]
        with torch.no_grad(), ResidualTap(model) as tap:
            logits = model(input_ids=b).logits
            h = tap.stacked()                                            # [L+1, B, T, d]
        keep = ~sink_mask(h, lens.medians.float())
        seen += keep[:, :-1].numel(); sinks += int((~keep[:, :-1]).sum())
        keep[:, -1] = False                                              # no next token to score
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
        if (w0 // WINDOW_BATCH + 1) % 16 == 0:
            log(f"forward: {w0 + len(b)}/{end} windows, {time.time() - t0:.0f}s")
    h_all = torch.cat(hs, dim=1)                                         # [14, N, d] float32
    del hs
    meta = np.array(meta_rows, dtype=np.int64)
    n = h_all.shape[1]
    window, doc = meta[:, 0], meta[:, 2]
    y_all = torch.from_numpy(meta[:, 4])
    log(f"forward pass: {end} windows ({len(np.unique(window))} with sampled positions), {n} positions "
        f"from {len(np.unique(doc))} documents (ids {doc.min()}-{doc.max()}) in {time.time() - t0:.0f}s; "
        f"sink positions: {100 * sinks / seen:.2f}%")

    # ---- model-level quantities
    model_nll, model_ent, model_ok, target_norm = (torch.empty(n, dtype=torch.float64) for _ in range(4))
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

    # ---- 2a. ridge ensemble, layers 8-20
    store = ChunkStore(STATS)
    lam_rel = lens.meta["lam_rel"]
    ridge_keys = KEYS + NEW_KEYS
    out = {k: np.full((len(LENS_LAYERS), n), np.nan) for k in ridge_keys}
    t0 = time.time()
    for li, layer in enumerate(LENS_LAYERS):
        xtx = store.layer(layer)[0].sum(0)                               # [d+1, d+1] float64
        d = xtx.shape[0] - 1
        reg = torch.zeros(d + 1, dtype=torch.float64)
        reg[:d] = lam_rel * torch.diagonal(xtx)[:d].mean()               # as in ridge_solve
        g = torch.linalg.inv(xtx + torch.diag(reg))
        del xtx
        res, worst = measure_layer(lens, dec, h_all[li], h_all[-1], y_all, layer, ridge_keys, g)
        for k in ridge_keys:
            out[k][li] = res[k]
        rate = (time.time() - t0) / (li + 1)
        log(f"ridge layer {layer}: mean KL of the single ridge translator {res['s_kl'].mean():.4f}; "
            f"D_h vs raw_spread/est_norm max rel {worst:.1e}; {rate:.0f}s/layer, "
            f"~{rate * (len(LENS_LAYERS) - li - 1 + len(KL_LAYERS)) / 60:.0f} min left")
    del lens

    # ---- 2b. KL ensemble, layers 8, 14, 19 (lens index 0, 1, 2)
    kl_out = {k: np.full((len(KL_LAYERS), n), np.nan) for k in KL_KEYS}
    for i, layer in enumerate(KL_LAYERS):
        res, worst = measure_layer(kl_lens, dec, h_all[LENS_LAYERS.index(layer)], h_all[-1], y_all, i,
                                   KL_KEYS)
        for k in KL_KEYS:
            kl_out[k][i] = res[k]
        log(f"KL layer {layer}: mean KL of the single KL translator {res['s_kl'].mean():.4f} (ridge: "
            f"{out['s_kl'][LENS_LAYERS.index(layer)].mean():.4f}); D_h vs raw_spread/est_norm max rel "
            f"{worst:.1e}")
    assert all(np.isfinite(v).all() for v in out.values()), "a ridge value is not finite"
    assert all(np.isfinite(v).all() for v in kl_out.values()), "a KL-lens value is not finite"

    print("\nmean KL(model ‖ single translator) per layer")
    print(f"{'layer':>5s} {'ridge':>9s} {'KL lens':>9s}")
    for li, layer in enumerate(LENS_LAYERS):
        kl_s = f"{kl_out['s_kl'][KL_LAYERS.index(layer)].mean():9.4f}" if layer in KL_LAYERS else ""
        print(f"{layer:5d} {out['s_kl'][li].mean():9.4f} {kl_s}")

    per_pos = dict(window=window, pos=meta[:, 1], doc=doc, token=meta[:, 3], target=meta[:, 4],
                   model_nll=model_nll.numpy(), model_ent=model_ent.numpy(), model_ok=model_ok.numpy(),
                   target_norm=target_norm.numpy())
    assert all(np.isfinite(v).all() for v in per_pos.values())
    np.savez_compressed(
        args.out, layers=np.array(LENS_LAYERS), kl_layers=np.array(KL_LAYERS), **per_pos,
        **{k: v.astype(np.float64) for k, v in out.items()},
        **{f"kl_{k}": v.astype(np.float64) for k, v in kl_out.items()},
        config=json.dumps(dict(model=MODEL, dataset=DATASET, lens=LENS, kl_lens=args.kl_lens, stats=STATS,
                               ctx=CTX, first_doc=FIRST_DOC, docs_consumed=int(docs_used),
                               windows_total=len(win), end_window=end, positions=POSITIONS, seed=SEED,
                               n=n, layers=LENS_LAYERS, kl_layers=KL_LAYERS,
                               window_index="index in the test stream front[1793:]",
                               doc_index="cumulative end-of-text count over the test stream",
                               kl_lens_meta=kl_lens.meta, docstring_sha256=doc_hash)))
    log(f"written {args.out}")


if __name__ == "__main__":
    main()
