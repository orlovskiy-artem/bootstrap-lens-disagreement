"""Analytic checks for the decomposition (risk R7).

Run with:  PYTHONPATH=src .venv/bin/python tests/test_uncertainty.py
(also collected by pytest if it is installed).
"""

import math

import numpy as np
import torch

from bayeslens.uncertainty import coarsen_topk, decompose


def _logp(p):
    return torch.log(torch.as_tensor(p, dtype=torch.float64))


def test_identical_members_have_no_epistemic():
    p = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    out = decompose(torch.log(p).expand(8, 3))
    assert abs(out["epi"].item()) < 1e-15
    assert abs(out["tot"].item() - out["ale"].item()) < 1e-15


def test_disjoint_one_hot_members_are_purely_epistemic():
    k = 4
    eps = 1e-300                                  # stand-in for an exact zero
    p = torch.full((k, k), eps, dtype=torch.float64)
    p[torch.arange(k), torch.arange(k)] = 1.0
    out = decompose(torch.log(p))
    assert abs(out["ale"].item()) < 1e-12
    assert abs(out["epi"].item() - math.log(k)) < 1e-12
    assert abs(out["tot"].item() - math.log(k)) < 1e-12


def test_agreeing_flat_members_are_purely_aleatoric():
    v = 10
    out = decompose(torch.full((6, v), -math.log(v), dtype=torch.float64))
    assert abs(out["ale"].item() - math.log(v)) < 1e-12
    assert abs(out["epi"].item()) < 1e-15


def test_matches_brute_force_numpy():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(16, 5, 200)) * 3
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    pbar = p.mean(0)
    tot = -(pbar * np.log(pbar)).sum(-1)
    ale = -(p * np.log(p)).sum(-1).mean(0)
    out = decompose(_logp(p))
    assert np.allclose(out["tot"].numpy(), tot, atol=1e-12)
    assert np.allclose(out["ale"].numpy(), ale, atol=1e-12)
    assert np.allclose(out["epi"].numpy(), tot - ale, atol=1e-12)


def test_kl_form_survives_tiny_disagreement():
    """Members differ at the 1e-9 level. The entropy difference loses the signal
    to cancellation; the KL form must stay non-negative and of the right size."""
    rng = np.random.default_rng(1)
    base = rng.normal(size=5000) * 2
    logits = base[None] + 1e-9 * rng.normal(size=(16, 5000))
    logp = torch.log_softmax(torch.as_tensor(logits), dim=-1)
    out = decompose(logp)
    assert out["epi"].item() >= 0
    assert 1e-20 < out["epi"].item() < 1e-16     # ~ variance of the perturbation / 2


def test_topk_coarsening_is_a_lower_bound_and_converges():
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(16, 3, 1000)) * 3
    logp = torch.log_softmax(torch.as_tensor(logits), dim=-1)
    full = decompose(logp)["epi"]
    prev = torch.zeros_like(full)
    for k_top in (8, 64, 512, 999):
        part = decompose(coarsen_topk(logp, k_top))["epi"]
        assert (part <= full + 1e-12).all()
        assert (part >= prev - 1e-12).all()
        prev = part
    assert torch.allclose(prev, full, atol=1e-9)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
