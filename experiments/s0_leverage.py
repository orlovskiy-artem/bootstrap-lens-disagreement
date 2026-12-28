"""Leverage of the state at every S0 position — the one quantity S0 did not store.

A1 in docs/11-artifacts.md: does lens disagreement predict the lens's reading error
beyond the leverage x̃ᵀ(X̃ᵀX̃ + λI)⁻¹x̃ of the state under the lens's own fitting
statistics? experiments/a1_leverage.py answered that on the S1 fact prompts. This
pass adds leverage for the 49,152 natural-text positions of S0, so that
experiments/a1_leverage_s0.py can answer it there.

The positions are not re-sampled: the (window, position) pairs are read from
s0_measures.npz, the same held-out windows are rebuilt, and the token and
next-token ids and the model's output entropy are checked against what S0 stored.
Leverage is computed exactly as in s1_measure.py. CPU only; activations are held in
memory one batch of windows at a time (D-04).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bayeslens.provenance import pinned_revision, validate_lens_revision

from bayeslens.corpus import HELDOUT_DOCS, doc_order, windows_from_docs
from bayeslens.hooks import ResidualTap
from bayeslens.stats import ChunkStore, with_intercept
from s0_measure import entropy, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measures", default="results/phaseA/s0_measures.npz")
    ap.add_argument("--stats", default="results/phaseA/stats")
    ap.add_argument("--out", default="results/phaseA/s0_leverage.npz")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    z = np.load(args.measures)
    cfg = json.loads(str(z["config"]))
    meta = cfg["main_meta"]
    layers = [int(l) for l in z["layers"]]
    window, pos, n = z["window"], z["pos"], len(z["window"])

    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=pinned_revision(cfg["model"], cfg.get("revision")))
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=pinned_revision(cfg["model"], cfg.get("revision")), dtype=torch.float32).eval()

    # ---- the same held-out windows as s0_measure.py ---------------------------
    from datasets import load_dataset
    texts = load_dataset(cfg["dataset"], split="train")["text"]
    order = doc_order(len(texts), seed=meta.get("doc_order_seed", 0))
    back = [texts[i] for i in order[-HELDOUT_DOCS:]]
    need = (cfg["skip"] + cfg["windows"]) * cfg["ctx"]
    win, _ = windows_from_docs(tok, back, cfg["ctx"], need)
    win = win[cfg["skip"]:]
    assert int(window.max()) < len(win)

    # ---- (X̃ᵀX̃ + λI)⁻¹ per layer, as in s1_measure.py --------------------------
    store = ChunkStore(args.stats)
    lam_rel, g, t0 = meta["lam_rel"], {}, time.time()
    for layer in layers:
        xtx = store.layer(layer)[0].sum(0)
        d = xtx.shape[0] - 1
        reg = torch.zeros(d + 1, dtype=torch.float64)
        reg[:d] = lam_rel * torch.diagonal(xtx)[:d].mean()
        g[layer] = torch.linalg.inv(xtx + torch.diag(reg))
    log(f"{len(layers)} inverses in {time.time() - t0:.0f}s (lam_rel {lam_rel}, "
        f"{store.n_chunks} chunks)")

    # ---- forward pass ----------------------------------------------------------
    lev = np.full((len(layers), n), np.nan)
    ent = np.full(n, np.nan)
    rows_of = {int(w): np.flatnonzero(window == w) for w in np.unique(window)}
    t0 = time.time()
    for w0 in range(0, len(win), 8):
        b = win[w0 : w0 + 8]
        if not any(w0 + i in rows_of for i in range(len(b))):
            continue
        with torch.no_grad(), ResidualTap(model) as tap:
            logits = model(input_ids=b).logits
            h = tap.stacked()                                            # [L+1, B, T, d]
        for i in range(len(b)):
            rows = rows_of.get(w0 + i)
            if rows is None:
                continue
            ti = torch.from_numpy(pos[rows])
            assert np.array_equal(b[i, ti].numpy(), z["token"][rows]), "token ids differ from S0"
            assert np.array_equal(b[i, ti + 1].numpy(), z["target"][rows]), "targets differ from S0"
            lp = logits[i, ti].double().log_softmax(-1)
            ent[rows] = entropy(lp.exp(), lp).numpy()
            for li, layer in enumerate(layers):
                x = with_intercept(h[layer, i, ti].double())
                lev[li, rows] = torch.einsum("np,pq,nq->n", x, g[layer], x).numpy()
        if (w0 // 8 + 1) % 16 == 0:
            log(f"forward: {w0 + len(b)}/{len(win)} windows, {time.time() - t0:.0f}s")
    assert not np.isnan(lev).any() and not np.isnan(ent).any()
    err = float(np.abs(ent - z["model_ent"]).max())
    log(f"forward pass done in {time.time() - t0:.0f}s; model output entropy vs S0: "
        f"max |Δ| = {err:.1e} nats")
    assert err < 1e-2, "these are not the states S0 measured"

    np.savez_compressed(args.out, layers=np.array(layers), window=window, pos=pos, leverage=lev,
                        config=json.dumps(dict(measures=args.measures, stats=args.stats,
                                               lam_rel=lam_rel, max_entropy_diff=err)))
    log(f"written {args.out}")


if __name__ == "__main__":
    main()
