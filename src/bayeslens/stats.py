"""Streaming sufficient statistics for closed-form lenses (decision D-04).

Activations are never stored. Per lens layer l we keep only

    XtX = X̃ᵀ X̃             [d+1, d+1]      X̃ = [h_l, 1]
    XtR = X̃ᵀ (h_L − h_l)   [d+1, d]        residual target, as in the tuned lens

accumulated in separate *chunks* of the corpus, so that a bootstrap ensemble of
ridge lenses is a matter of re-summing chunks and re-solving, not re-running the
model.

Full rank, not PCA-reduced
--------------------------
docs/09-getting-started.md specified a PCA-reduced input (p = 256). Measured on
pythia-410m (2026-11-10), that lens is worse than the plain logit lens in late
layers: the top 256 principal components keep only 63-79% of the variance and the
discarded directions carry real predictive information. The full-rank map with a
residual target was best at every layer tested, so it is the default here. A
PCA-reduced lens can still be derived from these statistics afterwards.

Sink tokens
-----------
A small share of positions carry residual norms 30-40x the median at mid depth:
position 0 of every window, the end-of-text separator, and some newline tokens
early in a document. Least squares in residual space would be dominated by them
(norm² is ~1000x a normal token), so they are excluded from every statistic. The
split is cleanly bimodal on pythia-410m (nothing between 3x and 30x), so the
threshold is not delicate.

Precision
---------
Statistics are accumulated in float64 and each chunk is stored in float32. The
rounding (~6e-8 relative) is about five orders of magnitude below the
chunk-to-chunk sampling variation it sits next to, and every solve is done in
float64. The all-chunk total is also kept in float64 so this can be checked.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

SINK_RATIO = 5.0


def layer_medians(h: torch.Tensor) -> torch.Tensor:
    """Median residual norm per layer, ignoring position 0.  h: [L+1, B, T, d]."""
    norms = h[:, :, 1:].norm(dim=-1)
    return norms.reshape(norms.shape[0], -1).median(dim=1).values


def sink_mask(h: torch.Tensor, medians: torch.Tensor, ratio: float = SINK_RATIO) -> torch.Tensor:
    """True where a position is a sink token.  h: [L+1, B, T, d] -> [B, T] bool.

    A position is a sink if its norm exceeds ``ratio`` x the layer median at any
    block output below the last one, or if it is position 0.
    """
    norms = h[1:-1].norm(dim=-1)                       # blocks 1 .. L-1
    rel = norms / medians[1:-1, None, None].to(norms)
    mask = rel.max(dim=0).values > ratio
    mask[:, 0] = True
    return mask


def with_intercept(h: torch.Tensor) -> torch.Tensor:
    """[..., d] -> [..., d+1], appending a constant 1."""
    ones = torch.ones(*h.shape[:-1], 1, dtype=h.dtype, device=h.device)
    return torch.cat([h, ones], dim=-1)


class ChunkAccumulator:
    """Accumulates XtX / XtR for one chunk, over all lens layers, in float64."""

    def __init__(self, n_layers: int, d: int):
        self.n = 0
        self.xtx = torch.zeros(n_layers, d + 1, d + 1, dtype=torch.float64)
        self.xtr = torch.zeros(n_layers, d + 1, d, dtype=torch.float64)

    def add(self, h: torch.Tensor):
        """h: [L+1, N, d] residuals at the kept positions (layers 0 .. L)."""
        n_layers = self.xtx.shape[0]
        final = h[n_layers].double()
        for l in range(n_layers):
            hl = h[l].double()
            x = with_intercept(hl)
            self.xtx[l] += x.T @ x
            self.xtr[l] += x.T @ (final - hl)
        self.n += h.shape[1]

    def add_(self, other: "ChunkAccumulator"):
        self.n += other.n
        self.xtx += other.xtx
        self.xtr += other.xtr


def _triu(d1: int):
    return np.triu_indices(d1)


def save_chunk(acc: ChunkAccumulator, stats_dir: str, index: int):
    """Write one chunk: packed upper triangle of XtX and XtR, both float32."""
    stem = os.path.join(stats_dir, f"chunk_{index:03d}")
    iu = _triu(acc.xtx.shape[-1])
    xtx = acc.xtx.numpy()
    np.save(stem + ".xtx.npy", xtx[:, iu[0], iu[1]].astype(np.float32))
    np.save(stem + ".xtr.npy", acc.xtr.numpy().astype(np.float32))
    with open(stem + ".json", "w") as f:               # written last: marks the chunk complete
        json.dump({"n": acc.n}, f)


def chunk_done(stats_dir: str, index: int) -> bool:
    return os.path.exists(os.path.join(stats_dir, f"chunk_{index:03d}.json"))


class ChunkStore:
    """Read-only, memory-mapped access to the saved chunks."""

    def __init__(self, stats_dir: str):
        stems = sorted(f[:-5] for f in os.listdir(stats_dir)
                       if f.startswith("chunk_") and f.endswith(".json"))
        if not stems:
            raise FileNotFoundError(f"no completed chunks in {stats_dir}")
        self.n = np.array([json.load(open(os.path.join(stats_dir, s + ".json")))["n"]
                           for s in stems])
        self._xtx = [np.load(os.path.join(stats_dir, s + ".xtx.npy"), mmap_mode="r") for s in stems]
        self._xtr = [np.load(os.path.join(stats_dir, s + ".xtr.npy"), mmap_mode="r") for s in stems]
        self.n_chunks = len(stems)
        self.n_layers, self.d1, self.d = self._xtr[0].shape
        self._iu = _triu(self.d1)

    def layer(self, l: int):
        """Statistics of layer ``l`` for every chunk, in float64.

        Returns (xtx [C, d+1, d+1], xtr [C, d+1, d]).
        """
        xtx = np.zeros((self.n_chunks, self.d1, self.d1))
        for c, packed in enumerate(self._xtx):
            xtx[c][self._iu] = packed[l]
            xtx[c] += np.triu(xtx[c], 1).T
        xtr = np.stack([np.asarray(m[l], dtype=np.float64) for m in self._xtr])
        return torch.from_numpy(xtx), torch.from_numpy(xtr)
