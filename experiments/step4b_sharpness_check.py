"""Step 4b — is U_epi just tracking how flat the distribution is?

U_epi in nats is, to second order, half the variance *under p* of the members'
logit disagreement. A peaked p therefore suppresses it no matter how much the
lenses disagree, and a flat p inflates it (risk R1). This script puts U_epi next
to two disagreement measures that do not depend on how peaked p is:

    D_h   relative spread of the members' estimates of h_L
          sqrt( mean_k ‖ĥ_k − ĥ̄‖² ) / ‖ĥ̄‖
    D_z   spread of the members' logits over the 100 most probable tokens,
          each token weighted equally (per-member mean removed)

on the 36-prompt panel of step4_decomposition.py, and reports the rank
correlation of each with U_ale across prompts, per layer. A miniature of S0.
"""

from __future__ import annotations

import argparse

import torch
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer
from bayeslens.provenance import pinned_revision, validate_lens_revision

from bayeslens.hooks import ResidualTap
from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.probe import Decoder
from bayeslens.uncertainty import decompose
from step4_decomposition import PANEL


@torch.no_grad()
def measures(model, tok, lens, dec, prompt, layers):
    ids = tok(prompt, return_tensors="pt").input_ids
    with ResidualTap(model) as tap:
        model.gpt_neox(input_ids=ids)
        h = tap.stacked()[:, 0, -1].double()
    out = {}
    for l in layers:
        est = lens.predict_members(h[l], l)                              # [K, d]
        mean = est.mean(0)
        d_h = float(((est - mean).pow(2).sum(-1).mean()).sqrt() / mean.norm())
        z = dec.unembed(dec.ln(est))                                     # [K, V]
        logp = z.log_softmax(-1)
        u = decompose(logp)
        top = (logp.exp().mean(0)).topk(100).indices
        zt = z[:, top]
        zt = zt - zt.mean(-1, keepdim=True)
        d_z = float((zt - zt.mean(0)).pow(2).mean())
        out[l] = (float(u["ale"]), float(u["epi"]), d_h, d_z)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default=None, help="Immutable model/tokenizer commit (verified 410M revision by default)")
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--lens", default="results/phaseA/lens_K16_m32_seed0.pt")
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 8, 12, 14, 16, 18, 20, 22, 23])
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision))
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision), dtype=torch.float32).eval()
    lens, dec = LensEnsemble.load(args.lens), Decoder(model)
    validate_lens_revision(lens.meta, args.model, pinned_revision(args.model, args.revision))

    data = {kind: [measures(model, tok, lens, dec, p, args.layers) for p in prompts]
            for kind, prompts in PANEL.items()}
    kinds = list(PANEL)
    names = ("U_ale", "U_epi", "D_h", "D_z")
    mean = lambda kind, l, i: sum(m[l][i] for m in data[kind]) / len(data[kind])

    print(f"lens: {args.lens}\n")
    print("Category means (known / fictitious / open-ended)")
    print(f"{'layer':>5} " + " ".join(f"{n:>26}" for n in names))
    for l in args.layers:
        cells = [" / ".join(f"{mean(k, l, i):.4g}" for k in kinds) for i in range(4)]
        print(f"{l:>5} " + " ".join(f"{c:>26}" for c in cells))

    print("\nSpearman rank correlation with U_ale across all 36 prompts")
    print(f"{'layer':>5} {'U_epi':>8} {'D_h':>8} {'D_z':>8}   |  within the two 'capital of' kinds only (24)")
    for l in args.layers:
        allp = [m[l] for k in kinds for m in data[k]]
        cap = [m[l] for k in kinds[:2] for m in data[k]]
        rho = lambda rows, i: spearmanr([r[0] for r in rows], [r[i] for r in rows])[0]
        print(f"{l:>5} {rho(allp, 1):>8.2f} {rho(allp, 2):>8.2f} {rho(allp, 3):>8.2f}   |  "
              f"{rho(cap, 1):>8.2f} {rho(cap, 2):>8.2f} {rho(cap, 3):>8.2f}")

    print("\nFictitious / known ratio of category means")
    print(f"{'layer':>5} {'U_epi':>8} {'D_h':>8} {'D_z':>8}")
    for l in args.layers:
        print(f"{l:>5} " + " ".join(f"{mean('fictitious', l, i) / mean('known', l, i):>8.2f}"
                                    for i in (1, 2, 3)))


if __name__ == "__main__":
    main()
