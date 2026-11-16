"""Residual-stream access for GPT-NeoX-style models (the Pythia family).

Why hooks instead of ``output_hidden_states=True``: in transformers 5.x the last
entry of ``hidden_states`` is taken *after* the final LayerNorm, so it is not the
residual stream. Decoding it through the final LayerNorm again applies the norm
twice. Verified on pythia-410m, 2026-11-10 (see docs/00-research-log.md).

Layer indexing used everywhere in this project:

    h_0        output of the embedding (input to block 1)
    h_l        output of block l,  l = 1 .. L
    h_L        what the model's own final LayerNorm + unembedding read
"""

from __future__ import annotations

import torch


def lens_parts(model):
    """Return (blocks, final_layer_norm, unembedding) for a GPT-NeoX causal LM."""
    base = getattr(model, "gpt_neox", None)
    if base is None or not hasattr(base, "final_layer_norm"):
        raise RuntimeError(
            f"{type(model).__name__} is not a GPT-NeoX model; add its layout to hooks.lens_parts"
        )
    return base.layers, base.final_layer_norm, model.get_output_embeddings()


class ResidualTap:
    """Capture h_0 .. h_L on every forward pass while the context is active.

        with ResidualTap(model) as tap:
            model.gpt_neox(input_ids=ids)
            h = tap.stacked()            # [L+1, batch, seq, d]
    """

    def __init__(self, model):
        self.blocks, _, _ = lens_parts(model)
        self.acts: dict[int, torch.Tensor] = {}
        self._handles = []

    def _pre(self, _mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        self.acts[0] = h.detach()

    def _post(self, idx):
        def hook(_mod, _args, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            self.acts[idx] = h.detach()

        return hook

    def __enter__(self):
        self._handles.append(
            self.blocks[0].register_forward_pre_hook(self._pre, with_kwargs=True)
        )
        for i, block in enumerate(self.blocks):
            self._handles.append(block.register_forward_hook(self._post(i + 1)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.acts.clear()

    def stacked(self) -> torch.Tensor:
        n = len(self.blocks) + 1
        return torch.stack([self.acts[i] for i in range(n)])
