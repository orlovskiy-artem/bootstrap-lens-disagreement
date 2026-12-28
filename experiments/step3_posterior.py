"""Step 3 — make it a posterior: do the bootstrap lenses agree?

For each prompt and layer, print the all-data lens's top token and how the K
bootstrap members vote. The pass condition in docs/09-getting-started.md is
qualitative: on a known fact the members agree on the answer in late layers; on a
nonsense entity they visibly disagree. If they never disagree anywhere, the
posterior is too tight and everything downstream is vacuous.

Needs the ensemble files written by step2_ridge_lens.py. CPU only.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from bayeslens.provenance import pinned_revision, validate_lens_revision

from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.probe import Decoder, read_prompt

PROMPTS = [
    "The capital of France is",
    "The capital of Zqthar is",
    "He picked up the",
]


def show(tok, i: int) -> str:
    return repr(tok.decode([i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default=None, help="Immutable model/tokenizer commit (verified 410M revision by default)")
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--lens", nargs="+", default=["results/phaseA/lens_K16_m32_seed0.pt",
                                                  "results/phaseA/lens_K16_m2_seed0.pt"])
    ap.add_argument("--prompts", nargs="+", default=PROMPTS)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision))
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=pinned_revision(args.model, args.revision), dtype=torch.float32).eval()
    decoder = Decoder(model)

    for path in args.lens:
        lens = LensEnsemble.load(path)
        validate_lens_revision(lens.meta, args.model, pinned_revision(args.model, args.revision))
        m = lens.meta
        print(f"\n{'#' * 78}\n# {path}\n# K={m['k']}, {m['member_chunks']} of {m['n_chunks']} chunks "
              f"per member (~{m['tokens_per_member'] / 1e3:.0f}k tokens each)\n{'#' * 78}")
        summary = []
        for prompt in args.prompts:
            r = read_prompt(model, tok, lens, decoder, prompt)
            print(f"\nPROMPT: {prompt!r}" + ("   [read position is a sink token]" if r.is_sink else ""))
            print(f"{'layer':>5}  {'all-data lens top-1':<22} {'p':>5}  {'distinct':>8}  member votes")
            split_layers = 0
            for l in range(lens.n_layers + 1):
                top = int(r.point[l].argmax())
                votes = Counter(r.members[l].argmax(-1).tolist())
                split_layers += len(votes) > 1 and l < lens.n_layers
                tally = "  ".join(f"{show(tok, t)}×{c}" for t, c in votes.most_common(4))
                tag = "model" if l == lens.n_layers else str(l)
                print(f"{tag:>5}  {show(tok, top):<22} {r.point[l, top].exp():>5.2f}  "
                      f"{len(votes):>8}  {tally}")
            summary.append((prompt, split_layers))
        print("\nLayers (of 24) where the members do not all pick the same top token:")
        for prompt, n in summary:
            print(f"  {n:>2}  {prompt!r}")


if __name__ == "__main__":
    main()
