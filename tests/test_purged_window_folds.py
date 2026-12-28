"""Run from the repository root with python -m unittest discover -s tests -p test_purged_window_folds.py."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from purged_window_folds import fold_diagnostics, purged_splits, write_diagnostics
try:
    import a1_fresh_analysis as fresh
except ModuleNotFoundError as error:
    if error.name not in ("scipy", "scipy.stats"):
        raise
    fresh = None


class PurgedWindowTests(unittest.TestCase):
    def setUp(self):
        # Each pair of neighboring documents shares a contextual window.
        # Distinct window rows ensure every fold still has training data.
        self.doc = np.repeat(np.arange(20), 4)
        self.window = np.repeat(np.arange(20) // 2, 4) * 100 + np.tile([0, 1, 2, 3], 20)
        # Reproduce the fixed, seed-0 document assignment from the analysis.
        docs, inverse = np.unique(self.doc, return_inverse=True)
        assignments = np.empty(len(docs), dtype=int)
        assignments[np.random.default_rng(0).permutation(len(docs))] = np.arange(len(docs)) % 5
        self.fold = assignments[inverse]

    def test_purges_train_only_and_scores_every_row_once(self):
        scored = np.zeros(len(self.doc), dtype=int)
        removed = 0
        for train, test, diagnostic in purged_splits(self.doc, self.window, self.fold):
            self.assertFalse(np.intersect1d(self.doc[train], self.doc[test]).size)
            self.assertFalse(np.intersect1d(self.window[train], self.window[test]).size)
            self.assertTrue(np.array_equal(test, self.fold == diagnostic["fold"]))
            self.assertTrue(np.all(~train | ~test))
            scored += test
            removed += diagnostic["purged_rows"]
        self.assertTrue(np.array_equal(scored, np.ones_like(scored)))
        self.assertGreater(removed, 0)

    def test_no_shared_windows_keeps_original_training_rows(self):
        for train, test, d in purged_splits(self.doc, np.arange(len(self.doc)), self.fold):
            self.assertTrue(np.array_equal(train, ~test))
            self.assertEqual(d["purged_rows"], 0)

    def test_invalid_and_unusable_splits_fail_closed(self):
        with self.assertRaises(ValueError):
            purged_splits(self.doc, self.window[:-1], self.fold)
        with self.assertRaises(ValueError):
            purged_splits(self.doc, np.zeros(len(self.doc)), self.fold)
        bad_fold = self.fold.copy()
        bad_fold[0] = (bad_fold[0] + 1) % 5
        with self.assertRaises(ValueError):
            purged_splits(self.doc, self.window, bad_fold)

    @unittest.skipIf(fresh is None, "crossfit integration requires scipy, helper tests require only numpy")
    def test_crossfit_uses_purged_train_for_fit_and_transform(self):
        x = np.linspace(0, 1, len(self.doc))
        feats = {"x": x}
        expected = purged_splits(self.doc, self.window, self.fold)
        calls = []
        def fit(feats, cols, y, train):
            calls.append(train.copy())
            return np.zeros(1), 0.0
        def predict(feats, cols, train, beta, test_feats):
            self.assertTrue(np.array_equal(train, calls[-1]))
            return np.zeros(len(test_feats["x"]))
        with patch.object(fresh, "fit", fit), patch.object(fresh, "predict", predict):
            predictions, _ = fresh.crossfit(feats, ("x",), x, self.doc, self.fold,
                                           window=self.window)
        self.assertTrue(np.isfinite(predictions).all())
        self.assertEqual(len(calls), len(expected))
        for observed, (train, _, _) in zip(calls, expected):
            self.assertTrue(np.array_equal(observed, train))

    def test_diagnostics_roundtrip(self):
        diagnostics = fold_diagnostics(self.doc, self.window, self.fold)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "run.folds.json"
            write_diagnostics(path, diagnostics)
            self.assertEqual(json.loads(path.read_text()), diagnostics)
        self.assertEqual(len(diagnostics["folds"]), 5)
        self.assertTrue(all(d["shared_windows_after"] == 0 for d in diagnostics["folds"]))


if __name__ == "__main__":
    unittest.main()
