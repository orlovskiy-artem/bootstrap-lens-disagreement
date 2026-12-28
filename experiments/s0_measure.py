"""S0 / gate G1, measurement pass — per-token uncertainty measures on held-out text.

Question (Phase A′, docs/10-epistemic-steering-proposal.md §5): is the lens
posterior's disagreement anything other than a function of how flat the predicted
distribution is? Phase A answered "mostly not" on 36 hand-written prompts. This
pass collects the same quantities on thousands of held-out Pile positions so that
experiments/s0_analysis.py can test it properly.

For every sampled position and every lens layer l it records

    U_tot, U_ale, U_epi     the decomposition, full vocabulary, float64
    U_epi (half A, half B)  the same from members 0..K/2-1 and K/2..K-1
    D_h                     relative spread of the members' estimates of h_L
    D_z                     spread of the members' logits over the 100 most
                            probable tokens (definitions as in step4b)
    e_h                     actual relative error of the mean estimate of h_L
    lens NLL, lens KL       -log p̄_l(next token), KL(model ‖ p̄_l)
    top-1 match, p̄ max

and per position the model's own loss, output entropy and top-1 correctness.

The primary ensemble (ordinary bootstrap) is read at every sampled position. The
alternative ensemble (tempered bootstrap) is read at every ``--alt-every``-th
position, for the rank-stability half of G1.

Held-out windows start after the ones G0 was evaluated on. Activations are held in
memory only (D-04). CPU only. Resumable per layer.

PRE-REGISTERED READING (fixed before the run; the analysis script applies it)
----------------------------------------------------------------------------
Layers of interest: 8-20. "Entropy-free" measures: U_epi/U_tot, D_h, D_z.

  G1a  degeneracy      Spearman ρ(U_epi, U_ale) across positions, per layer.
                       docs/04 S0: fail if ρ ≥ 0.9 at the layers of interest;
                       target ρ < 0.7.
  G1b  rank stability  Spearman of U_epi between the two ensembles, per layer.
                       docs/04 S0: pass if > 0.8.
  A′   beyond entropy  Partial Spearman of each measure with (T1) the model's
                       own next-token loss and (T2) the lens's reading error
                       KL(model ‖ lens), given U_ale at that layer (50 quantile
                       bins). A measure "survives" if |partial ρ| ≥ 0.10 with
                       the 95% document-bootstrap interval excluding zero at
                       half or more of the layers of interest; "weak" if that
                       holds only at ≥ 0.05; otherwise "nothing".
                       The epistemic reading predicts a POSITIVE sign for T1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bayeslens.provenance import pinned_revision, validate_lens_revision, bind_cache, file_sha256, tree_sha256
from pathlib import Path

from bayeslens.corpus import HELDOUT_DOCS, doc_order, windows_from_docs
from bayeslens.hooks import ResidualTap
from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.probe import Decoder
from bayeslens.stats import sink_mask
from bayeslens.uncertainty import decompose

TOP_Z = 100
LAYER_KEYS = ("tot", "ale", "epi", "epi_a", "epi_b", "d_h", "d_z", "e_h", "lens_nll", "lens_kl",
              "top1_match", "pmax")


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def entropy(p: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    return -(p * logp).sum(-1)


@torch.no_grad()
def read_layer(lens, dec, h_l, h_last, logp_model, y, layer, check=False):
    """All layer-level measures for one batch.  h_l, h_last: [B, d] float64."""
    k = lens.k
    est = lens.predict_members(h_l, layer)                             # [K, B, d]
    mean = est.mean(0)
    d_h = (est - mean).pow(2).sum(-1).mean(0).sqrt() / mean.norm(dim=-1)
    e_h = (mean - h_last).norm(dim=-1) / h_last.norm(dim=-1)

    z = dec.unembed(dec.ln(est))                                       # [K, B, V] logits
    del est
    ref = decompose(z[:, :4].log_softmax(-1)) if check else None
    z -= z.max(-1, keepdim=True).values                                # one exp pass, in place
    p = z.exp()
    s = p.sum(-1, keepdim=True)
    p /= s
    z -= s.log()                                                       # z is now log p_k
    ent_k = entropy(p, z)                                              # [K, B]

    pm = p.mean(0)
    lpm = pm.log()
    tot, ale = entropy(pm, lpm), ent_k.mean(0)
    epi = tot - ale                                                    # float64; checked vs KL form
    if check:
        for name, val in (("tot", tot), ("ale", ale), ("epi", epi)):
            err = float((val[:4] - ref[name]).abs().max())
            assert err < 1e-10, f"fast path disagrees with decompose() on {name}: {err:.2e}"

    half = {}
    for tag, sl in (("a", slice(0, k // 2)), ("b", slice(k // 2, k))):
        ph = p[sl].mean(0)
        half[tag] = entropy(ph, ph.log()) - ent_k[sl].mean(0)

    top = pm.topk(TOP_Z, dim=-1).indices                               # [B, 100]
    zt = z.gather(-1, top.unsqueeze(0).expand(k, -1, -1))
    zt = zt - zt.mean(-1, keepdim=True)                                # drop per-member offset
    d_z = (zt - zt.mean(0, keepdim=True)).pow(2).mean((0, 2))

    pmax, top1 = pm.max(-1)
    return dict(
        tot=tot, ale=ale, epi=epi, epi_a=half["a"], epi_b=half["b"], d_h=d_h, d_z=d_z, e_h=e_h,
        lens_nll=-lpm.gather(-1, y[:, None])[:, 0],
        lens_kl=(logp_model.exp() * (logp_model - lpm)).sum(-1),
        top1_match=(top1 == logp_model.argmax(-1)).double(), pmax=pmax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default=None, help="Immutable model/tokenizer commit (verified 410M revision by default)")
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--dataset", default="NeelNanda/pile-10k")
    ap.add_argument("--lens", default="results/phaseA/lens_K16_m32_seed0.pt")
    ap.add_argument("--lens-alt", default="results/phaseA/lens_K16_m2_seed0.pt")
    ap.add_argument("--alt-every", type=int, default=4)
    ap.add_argument("--out", default="results/phaseA")
    ap.add_argument("--name", default="s0")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--skip-windows", type=int, default=128, help="held-out windows used by G0")
    ap.add_argument("--windows", type=int, default=512)
    ap.add_argument("--positions", type=int, default=32, help="positions sampled per window")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="default: all")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision))
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision), dtype=torch.float32).eval()
    dec = Decoder(model)
    lens = LensEnsemble.load(args.lens)
    validate_lens_revision(lens.meta, args.model, pinned_revision(args.model, args.revision))
    n_layers = lens.n_layers
    layers = list(range(n_layers)) if args.layers is None else args.layers

    # ---- held-out windows, with a document id for every token ----------------
    from datasets import load_dataset
    texts = load_dataset(args.dataset, split="train")["text"]
    order = doc_order(len(texts), seed=lens.meta.get("doc_order_seed", 0))
    back = [texts[i] for i in order[-HELDOUT_DOCS:]]
    need = (args.skip_windows + args.windows) * args.ctx
    win, docs_used = windows_from_docs(tok, back, args.ctx, need)
    if len(win) < args.skip_windows + args.windows:
        raise SystemExit(f"held-out text gives only {len(win)} windows; asked for "
                         f"{args.skip_windows}+{args.windows}")
    flat = win.reshape(-1)
    doc_of = torch.cumsum((flat == tok.eos_token_id).long(), 0)
    doc_of = (doc_of - (flat == tok.eos_token_id).long()).view_as(win)   # EOT belongs to its doc
    win, doc_of = win[args.skip_windows:], doc_of[args.skip_windows:]

    # ---- 1. forward pass; keep the sampled positions in memory ---------------
    gen = torch.Generator().manual_seed(args.seed)
    hs, meta_rows, t0 = [], [], time.time()
    seen = kept = 0
    for w0 in range(0, len(win), 8):
        b = win[w0 : w0 + 8]
        with torch.no_grad(), ResidualTap(model) as tap:
            logits = model(input_ids=b).logits
            h = tap.stacked()                                            # [L+1, B, T, d]
        keep = ~sink_mask(h, lens.medians.float())
        seen += keep[:, :-1].numel(); kept += int(keep[:, :-1].sum())
        keep[:, -1] = False                                              # no next token to score
        for i in range(len(b)):
            cand = keep[i].nonzero()[:, 0]
            ti = cand[torch.randperm(len(cand), generator=gen)[: args.positions]].sort().values
            hs.append(h[:, i, ti].clone())                               # [L+1, n_i, d]
            lp = logits[i, ti].double().log_softmax(-1)
            if not meta_rows:                                            # decoder == model head?
                err = float((dec.logp(h[-1, i, ti].double()) - lp).abs().max())
                assert err < 1e-3, f"float64 decoder disagrees with the model head: {err:.2e}"
                log(f"float64 decoder vs model head: max |Δ log p| = {err:.1e}")
            for j, t in enumerate(ti.tolist()):
                meta_rows.append((w0 + i, t, int(doc_of[w0 + i, t]), int(b[i, t]), int(b[i, t + 1])))
    h_all = torch.cat(hs, dim=1)                                         # [L+1, N, d] float32
    del hs
    meta = np.array(meta_rows, dtype=np.int64)
    n = h_all.shape[1]
    y_all = torch.from_numpy(meta[:, 4])
    log(f"forward pass: {len(win)} windows, {n} positions from {len(np.unique(meta[:, 2]))} "
        f"documents in {time.time() - t0:.0f}s; sink positions excluded: "
        f"{100 * (1 - kept / seen):.2f}%")

    # ---- model-level targets --------------------------------------------------
    model_nll, model_ent, model_ok = (torch.empty(n, dtype=torch.float64) for _ in range(3))
    for s in range(0, n, args.batch):
        sl = slice(s, s + args.batch)
        lp = dec.logp(h_all[-1, sl].double())
        model_nll[sl] = -lp.gather(-1, y_all[sl, None])[:, 0]
        model_ent[sl] = entropy(lp.exp(), lp)
        model_ok[sl] = (lp.argmax(-1) == y_all[sl]).double()
    log(f"model on these positions: perplexity {float(model_nll.mean().exp()):.2f}, "
        f"top-1 accuracy {float(model_ok.mean()):.3f}, mean entropy {float(model_ent.mean()):.3f}")

    # ---- 2. per-layer decode, cached per layer --------------------------------
    cfg = dict(model=args.model, dataset=args.dataset, ctx=args.ctx, skip=args.skip_windows,
               windows=args.windows, positions=args.positions, seed=args.seed, n=n,
               alt_every=args.alt_every)
    cfg.update(revision=pinned_revision(args.model, args.revision), lens_sha256=file_sha256(args.lens),
               alt_lens_sha256=file_sha256(args.lens_alt),
               windows_sha256=hashlib.sha256(win.numpy().tobytes()).hexdigest(),
               source_sha256=tree_sha256(Path(__file__).resolve().parents[1] / "src"),
               experiments_sha256=tree_sha256(Path(__file__).resolve().parent))
    key = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
    parts = os.path.join(args.out, f"{args.name}_parts_{key}")
    bind_cache(parts, cfg)

    def run(ens, label, index):
        m = len(index)
        out = {k_: np.full((n_layers, m), np.nan) for k_ in LAYER_KEYS}
        t_start, done = time.time(), 0
        for layer in layers:
            path = os.path.join(parts, f"{label}_L{layer:02d}.npz")
            if os.path.exists(path):
                z = np.load(path)
                for k_ in LAYER_KEYS:
                    out[k_][layer] = z[k_]
                continue
            rows = {k_: [] for k_ in LAYER_KEYS}
            for s in range(0, m, args.batch):
                ix = index[s : s + args.batch]
                h_last = h_all[-1, ix].double()
                r = read_layer(ens, dec, h_all[layer, ix].double(), h_last, dec.logp(h_last),
                               y_all[ix], layer, check=(s == 0))
                for k_ in LAYER_KEYS:
                    rows[k_].append(r[k_].numpy())
            for k_ in LAYER_KEYS:
                out[k_][layer] = np.concatenate(rows[k_])
            np.savez(path, **{k_: out[k_][layer] for k_ in LAYER_KEYS})
            done += 1
            rate = (time.time() - t_start) / done
            left = sum(not os.path.exists(os.path.join(parts, f"{label}_L{j:02d}.npz"))
                       for j in layers)
            log(f"{label} layer {layer}: {rate:.0f}s/layer, ~{rate * left / 60:.0f} min left "
                f"for this ensemble")
        return out

    index_all = torch.arange(n)
    index_alt = index_all[:: args.alt_every]
    main_out = run(lens, "main", index_all)
    main_meta = lens.meta
    del lens
    alt = LensEnsemble.load(args.lens_alt)
    validate_lens_revision(alt.meta, args.model, pinned_revision(args.model, args.revision))
    alt_out = run(alt, "alt", index_alt)

    final = os.path.join(args.out, f"{args.name}_measures.npz")
    np.savez_compressed(
        final,
        layers=np.array(layers), window=meta[:, 0], pos=meta[:, 1], doc=meta[:, 2],
        token=meta[:, 3], target=meta[:, 4], alt_index=index_alt.numpy(),
        model_nll=model_nll.numpy(), model_ent=model_ent.numpy(), model_ok=model_ok.numpy(),
        **{f"main_{k_}": v.astype(np.float64) for k_, v in main_out.items()},
        **{f"alt_{k_}": v.astype(np.float64) for k_, v in alt_out.items()},
        config=json.dumps(dict(cfg, layers=layers, lens=args.lens, lens_alt=args.lens_alt,
                               main_meta=main_meta, alt_meta=alt.meta, docs_heldout_used=docs_used)))
    log(f"written {final}")


if __name__ == "__main__":
    main()
