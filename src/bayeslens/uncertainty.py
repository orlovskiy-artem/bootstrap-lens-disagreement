"""Epistemic / aleatoric decomposition of an ensemble of predictive distributions.

    U_tot = H[ mean_k p_k ]
    U_ale = mean_k H[ p_k ]
    U_epi = U_tot − U_ale = mean_k KL( p_k ‖ mean_k p_k )

``U_epi`` is a small difference of two larger numbers (risk R7). It is therefore
computed directly from the KL form, where each member KL is non-negative
although individual token terms can have either sign. The entropy difference is returned
alongside as ``epi_check`` so the two can be compared.

Everything is float64 and works on log-probabilities.
"""

from __future__ import annotations

import math

import torch


def _entropy(logp: torch.Tensor) -> torch.Tensor:
    p = logp.exp()
    return -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(dim=-1)


def decompose(logp: torch.Tensor) -> dict[str, torch.Tensor]:
    """logp: [K, ..., V] log-probabilities, one distribution per ensemble member.

    Returns a dict of tensors shaped [...]: tot, ale, epi, epi_check (all in nats).
    """
    logp = logp.double()
    k = logp.shape[0]
    log_mean = torch.logsumexp(logp, dim=0) - math.log(k)
    tot = _entropy(log_mean)
    ale = _entropy(logp).mean(dim=0)
    p = logp.exp()
    kl = torch.where(p > 0, p * (logp - log_mean), torch.zeros_like(p)).sum(dim=-1)
    return {"tot": tot, "ale": ale, "epi": kl.mean(dim=0), "epi_check": tot - ale}


def coarsen_topk(logp: torch.Tensor, k_top: int) -> torch.Tensor:
    """Keep the ``k_top`` most probable tokens of the mean predictive and merge the
    rest into one bucket.  [K, ..., V] -> [K, ..., k_top+1].

    Merging outcomes can only lose information, so the epistemic term computed on
    the coarsened distributions is a lower bound on the full-vocabulary value.
    This is the top-k variant to use; renormalising over the top k is not.
    """
    logp = logp.double()
    log_mean = torch.logsumexp(logp, dim=0) - math.log(logp.shape[0])
    idx = log_mean.topk(k_top, dim=-1).indices                         # [..., k_top]
    kept = torch.gather(logp, -1, idx.unsqueeze(0).expand(logp.shape[0], *idx.shape))
    rest = torch.log1p(-kept.exp().sum(dim=-1).clamp(max=1.0 - 1e-15)).unsqueeze(-1)
    return torch.cat([kept, rest], dim=-1)
