"""Read one prompt through the lens ensemble at every layer.

Everything here is float64 (risk R7): the model runs in its own dtype, the
residuals are cast up, and a float64 copy of the final LayerNorm and unembedding
does the decoding.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from bayeslens.hooks import ResidualTap, lens_parts
from bayeslens.lens.ensemble import LensEnsemble
from bayeslens.stats import SINK_RATIO


class Decoder:
    """Final LayerNorm + unembedding in float64."""

    def __init__(self, model):
        _, ln, unembed = lens_parts(model)
        self.ln = copy.deepcopy(ln).double()
        self.unembed = copy.deepcopy(unembed).double()

    @torch.no_grad()
    def logp(self, h_final: torch.Tensor) -> torch.Tensor:
        """Estimated final residual [..., d] -> log-probabilities [..., V]."""
        return self.unembed(self.ln(h_final)).log_softmax(-1)


@dataclass
class Reading:
    prompt: str
    members: torch.Tensor   # [L+1, K, V] log-probs; row L is the model itself, repeated
    point: torch.Tensor     # [L+1, V]    log-probs from the all-data lens; row L is the model
    is_sink: bool           # the read position has an outlier norm; the lens was not fit on such


@torch.no_grad()
def read_prompt(model, tokenizer, lens: LensEnsemble, decoder: Decoder, prompt: str) -> Reading:
    """Decode the last position of ``prompt`` at every layer with every member."""
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    with ResidualTap(model) as tap:
        logits = model(input_ids=ids).logits[0, -1]
        h = tap.stacked()[:, 0, -1].double().cpu()                     # [L+1, d]
    n_layers = lens.n_layers
    rel = h[1:-1].norm(dim=-1) / lens.medians[1:-1]
    is_sink = bool(rel.max() > SINK_RATIO) or ids.shape[1] == 1

    model_logp = logits.double().cpu().log_softmax(-1)
    members = [decoder.logp(lens.predict_members(h[l], l)) for l in range(n_layers)]
    members.append(model_logp.expand(lens.k, -1))
    point = [decoder.logp(lens.predict_point(h[l], l)) for l in range(n_layers)]
    point.append(model_logp)
    return Reading(prompt, torch.stack(members), torch.stack(point), is_sink)
