"""Fixed-length token windows from a document corpus.

Documents are concatenated with the end-of-text token between them and cut into
windows of ``ctx`` tokens, with no padding. This mirrors how Pythia was trained
(Pile documents joined by the separator and chunked), so every window is
in-distribution.

The document order is a fixed, seeded permutation. Statistics are taken from the
front of it and held-out text from the back, so the two never share a document.
"""

from __future__ import annotations

import numpy as np
import torch

HELDOUT_DOCS = 1000  # reserved at the back of the permutation, never used for fitting


def doc_order(n_docs: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n_docs)


def windows_from_docs(tokenizer, texts, ctx: int, n_tokens: int, max_doc_tokens: int = 8192):
    """Tokenise ``texts`` in order until ``n_tokens`` are available.

    Returns (windows [n_win, ctx] int64, number of documents consumed).
    Long documents are truncated to ``max_doc_tokens`` so one document cannot
    fill many windows.
    """
    eot = tokenizer.eos_token_id
    stream: list[int] = []
    used = 0
    step = 64
    for start in range(0, len(texts), step):
        batch = texts[start : start + step]
        enc = tokenizer(batch, add_special_tokens=False)["input_ids"]
        for ids in enc:
            stream.extend(ids[:max_doc_tokens])
            stream.append(eot)
            used += 1
            if len(stream) >= n_tokens:
                break
        if len(stream) >= n_tokens:
            break
    n_win = min(len(stream), n_tokens) // ctx
    windows = torch.tensor(stream[: n_win * ctx], dtype=torch.long).view(n_win, ctx)
    return windows, used
