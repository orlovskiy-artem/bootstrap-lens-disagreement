"""Revision split policy: keep document folds, purge shared contextual windows.

Historical outputs are untouched. A held-out row remains held out; only training
rows whose window occurs in the held-out fold are removed.
"""
import json
import warnings
from pathlib import Path

import numpy as np


def analysis_splits(doc, fold, window=None):
    """Backward-compatible entry point for imported analysis functions.

    Corrected data loaders and executable analyses always supply contextual
    windows. Legacy external callers without windows retain document-only folds
    with an explicit warning, rather than silently claiming the correction.
    """
    if window is None:
        warnings.warn("No contextual window IDs supplied: legacy document-only split", RuntimeWarning,
                      stacklevel=2)
        window = doc
    return purged_splits(doc, window, fold)


def purged_splits(doc, window, fold):
    """Return (train mask, test mask, diagnostic) for each nonempty fold."""
    doc, window, fold = (np.asarray(x) for x in (doc, window, fold))
    if doc.ndim != 1 or doc.shape != window.shape or doc.shape != fold.shape:
        raise ValueError("doc, window and fold must be aligned one-dimensional arrays")
    if not doc.size or not np.issubdtype(fold.dtype, np.integer) or (fold < 0).any():
        raise ValueError("nonempty arrays and nonnegative integer fold labels are required")
    if np.issubdtype(window.dtype, np.number) and not np.isfinite(window).all():
        raise ValueError("window IDs must be finite")
    splits = []
    for k in np.unique(fold):
        test = fold == k
        candidate = ~test
        if np.intersect1d(doc[candidate], doc[test]).size:
            raise ValueError("a document occurs in both training and held-out folds")
        shared = np.isin(window, np.unique(window[test]))
        train = candidate & ~shared
        if not train.any():
            raise ValueError(f"fold {k} has no training rows after shared-window purge")
        if np.intersect1d(doc[train], doc[test]).size:
            raise AssertionError("document leakage after purge")
        if np.intersect1d(window[train], window[test]).size:
            raise AssertionError("context-window leakage after purge")
        diagnostics = dict(fold=int(k), train_before=int(candidate.sum()),
                           train_after=int(train.sum()), purged_rows=int((candidate & shared).sum()),
                           test_rows=int(test.sum()), train_documents=int(np.unique(doc[train]).size),
                           test_documents=int(np.unique(doc[test]).size),
                           train_windows=int(np.unique(window[train]).size),
                           test_windows=int(np.unique(window[test]).size),
                           shared_windows_after=0, shared_documents_after=0)
        splits.append((train, test, diagnostics))
    return splits


def fold_diagnostics(doc, window, fold):
    return dict(policy="document-folds-with-shared-context-window-training-purge-v1",
                folds=[d for _, _, d in purged_splits(doc, window, fold)])


def write_diagnostics(path, diagnostics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(diagnostics, indent=2) + "\n")
