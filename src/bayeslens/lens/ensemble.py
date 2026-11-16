"""P1: bootstrap ensemble of closed-form ridge lenses (docs/02-method.md §4).

Each member is a full-rank affine map with a residual target, the closed-form
counterpart of the tuned lens:

    ĥ_L = h_l + [h_l, 1] · W_l          W_l = (XtX + λ·I)⁻¹ XtR

solved from re-summed chunk statistics. Ridge therefore shrinks toward the
identity map (the logit lens), not toward zero. Members differ only in which
chunks they drew.

``member_chunks`` sets how many chunks each member draws (with replacement).
Drawing all of them is the ordinary bootstrap. Drawing fewer gives each member
less data and therefore a wider spread: it acts as a posterior temperature of
roughly n_chunks / member_chunks. With millions of tokens the ordinary bootstrap
is very tight, so this is the knob docs/07-risks.md R1 asks to be reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from bayeslens.stats import ChunkStore, with_intercept


def ridge_solve(xtx: torch.Tensor, xtr: torch.Tensor, lam_rel: float) -> torch.Tensor:
    """Solve (XtX + λ·I) W = XtR with an unpenalised intercept, in float64.

    xtx: [d+1, d+1], xtr: [d+1, d].  λ = lam_rel · mean diagonal of the feature
    block, so it is relative to the scale of the data.
    """
    d = xtx.shape[0] - 1
    lam = lam_rel * torch.diagonal(xtx)[:d].mean()
    reg = torch.zeros(d + 1, dtype=xtx.dtype)
    reg[:d] = lam
    return torch.linalg.solve(xtx + torch.diag(reg), xtr)


@dataclass
class LensEnsemble:
    w_all: torch.Tensor       # [L, d+1, d]     lens fitted on every chunk (the point estimate)
    w: torch.Tensor           # [K, L, d+1, d]  bootstrap members
    medians: torch.Tensor     # [L+1]           residual-norm medians, for the sink filter
    meta: dict = field(default_factory=dict)

    @property
    def n_layers(self) -> int:
        return self.w_all.shape[0]

    @property
    def k(self) -> int:
        return self.w.shape[0]

    def to(self, dtype=None, device=None) -> "LensEnsemble":
        mv = lambda t: t.to(dtype=dtype, device=device)
        return LensEnsemble(mv(self.w_all), mv(self.w), mv(self.medians), self.meta)

    def predict_point(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        """Estimated h_L from h_l using the all-data lens.  [..., d] -> [..., d]."""
        return h + with_intercept(h) @ self.w_all[layer]

    def predict_members(self, h: torch.Tensor, layer: int) -> torch.Tensor:
        """Estimated h_L from every member.  [..., d] -> [K, ..., d]."""
        return h + torch.einsum("...p,kpd->k...d", with_intercept(h), self.w[:, layer])

    def save(self, path: str):
        f32 = lambda t: t.to(torch.float32)
        torch.save({"w_all": f32(self.w_all), "w": f32(self.w), "medians": f32(self.medians),
                    "meta": self.meta}, path)

    @staticmethod
    def load(path: str, dtype=torch.float64) -> "LensEnsemble":
        z = torch.load(path, map_location="cpu", weights_only=False)
        return LensEnsemble(z["w_all"], z["w"], z["medians"], z["meta"]).to(dtype=dtype)


def fit_ensemble(
    store: ChunkStore,
    medians: torch.Tensor,
    *,
    k: int = 16,
    member_chunks: int | None = None,
    lam_rel: float = 1e-3,
    seed: int = 0,
    meta: dict | None = None,
) -> LensEnsemble:
    """Fit the all-data lens and ``k`` bootstrap members from chunk statistics."""
    n_chunks = store.n_chunks
    m = n_chunks if member_chunks is None else member_chunks
    rng = np.random.default_rng(seed)
    counts = torch.from_numpy(np.stack([
        np.bincount(rng.integers(0, n_chunks, size=m), minlength=n_chunks) for _ in range(k)
    ]).astype(np.float64))                                             # [K, C]

    w_all, w = [], []
    for layer in range(store.n_layers):
        xtx, xtr = store.layer(layer)                                  # [C, d+1, d+1], [C, d+1, d]
        w_all.append(ridge_solve(xtx.sum(0), xtr.sum(0), lam_rel))
        w.append(torch.stack([
            ridge_solve(torch.einsum("c,cpq->pq", counts[j], xtx),
                        torch.einsum("c,cpd->pd", counts[j], xtr), lam_rel)
            for j in range(k)
        ]))
    info = dict(meta or {})
    info.update(k=k, member_chunks=m, n_chunks=n_chunks, lam_rel=lam_rel, seed=seed,
                tokens_total=int(store.n.sum()), tokens_per_member=float(store.n.mean() * m))
    return LensEnsemble(w_all=torch.stack(w_all), w=torch.stack(w, dim=1),
                        medians=medians.double(), meta=info)
