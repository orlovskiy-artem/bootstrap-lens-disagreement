import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from a4_analysis import label, KNOWN, subject_controls

class Controls(unittest.TestCase):
    def test_sign_reversal_is_not_a_strong_effect(self):
        pos, neg = (.109, .02, .2), (-.109, -.2, -.02)
        self.assertNotIn(label([(0.,-.1,.1),pos,neg,neg]), KNOWN[:2])
        self.assertEqual(label([pos,neg,neg,neg]),KNOWN[0])
        self.assertEqual(label([neg,pos,pos,pos]),KNOWN[1])

    def test_subject_alignment(self):
        ids = np.array([7,9])
        self.assertIsNone(subject_controls(None,ids))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'subjects.npz'
            np.savez(path,ids=ids,ent_subject=[2.,3.],pmax_subject=[.2,.3])
            np.testing.assert_equal(subject_controls(path,ids)[0],[2.,3.])
            with self.assertRaises(ValueError):
                subject_controls(path,ids[::-1])
            np.savez(path,ids=ids,ent_subject=[np.nan,3.],pmax_subject=[.2,.3])
            with self.assertRaises(ValueError):
                subject_controls(path,ids)
