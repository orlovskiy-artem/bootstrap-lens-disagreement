"""Step 1 — logit lens, no training.

Decode every layer's residual stream through the model's own final LayerNorm and
unembedding. Validates three things that break silently and poison everything
downstream: hidden-state extraction, LayerNorm, and the unembedding.

Pass condition: on "The capital of France is", early layers produce junk and
" Paris" climbs into the top-5 somewhere in the upper half and stays.

Runs on CPU by default -- pythia-410m is small enough, and the GPU on this box
is shared. See docs/09-getting-started.md.
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "The capital of France is",
    "The capital of Zqthar is",
    "He picked up the",
]


def get_lens_parts(model):
    """Return (final_layer_norm, unembed) for a GPT-NeoX-style model."""
    base = getattr(model, "gpt_neox", None)
    if base is None:  # transformers>=5 sometimes nests differently
        base = getattr(model, "model", None)
    if base is None or not hasattr(base, "final_layer_norm"):
        raise RuntimeError(
            f"Could not locate final_layer_norm on {type(model).__name__}; "
            f"attrs: {[a for a in dir(model) if not a.startswith('_')][:40]}"
        )
    unembed = getattr(model, "embed_out", None) or model.get_output_embeddings()
    return base.final_layer_norm, unembed


@torch.no_grad()
def logit_lens(model, tokenizer, prompt: str, topk: int = 5):
    ln, unembed = get_lens_parts(model)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model(**inputs, output_hidden_states=True)

    print(f"\n{'=' * 72}\nPROMPT: {prompt!r}")
    print(f"{'layer':>5}  {'entropy':>7}  top-{topk} tokens")
    print("-" * 72)

    rows = []
    last = len(out.hidden_states) - 1
    for layer, h in enumerate(out.hidden_states):
        # In transformers 5.x the last entry is already past the final LayerNorm;
        # applying it again distorts the final row (found 2026-11-10).
        z = unembed(h[:, -1]) if layer == last else unembed(ln(h[:, -1]))   # [1, vocab]
        p = z.float().softmax(-1)
        ent = -(p * p.clamp_min(1e-12).log()).sum().item()
        top = p.topk(topk)
        toks = [tokenizer.decode(i).replace("\n", "\\n") for i in top.indices[0]]
        shown = "  ".join(f"{t!r}:{v:.2f}" for t, v in zip(toks, top.values[0].tolist()))
        print(f"{layer:>5}  {ent:>7.3f}  {shown}")
        rows.append((layer, toks[0]))

    final = rows[-1][1]
    first = next((l for l, t in rows if t == final), None)
    print(f"\n  final top-1 = {final!r}; first reached at layer {first}"
          f" of {len(rows) - 1}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--device", default="cpu", help="cpu (default, polite) or cuda")
    ap.add_argument("--revision", default=None)
    args = ap.parse_args()

    if args.device == "cuda":
        from bayeslens.guard import preflight
        preflight(need_gpu_gib=4)

    print(f"Loading {args.model} on {args.device} ...")
    from bayeslens.provenance import pinned_revision
    revision = pinned_revision(args.model, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=torch.float32)
    model.to(args.device).eval()
    n_layers = model.config.num_hidden_layers
    print(f"  {n_layers} layers, d={model.config.hidden_size}, "
          f"vocab={model.config.vocab_size}")

    for prompt in PROMPTS:
        logit_lens(model, tokenizer, prompt)


if __name__ == "__main__":
    main()
