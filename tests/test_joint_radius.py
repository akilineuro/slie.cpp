"""Linear invariants of the late correction after radius enforcement."""
import unittest
from types import SimpleNamespace

try:
    import numpy as np
except ModuleNotFoundError:
    raise unittest.SkipTest("joint radius tests require NumPy")

from slie_cpp.planner import restore_joint


class JointRadius(unittest.TestCase):
    def test_clipping_preserves_fixed_comparison(self):
        rows = [[0,1,0],[0,0,1],[1,0,0]]
        edit, info = restore_joint([1,1,0],rows,[-.1,1],[.5,.9],[True,False])
        self.assertEqual(edit[0],1.)
        self.assertGreater(edit[2],.1)
        self.assertLessEqual(info["norm_ratio"],1.)

    def test_redundant_and_flat_comparisons_in_weighted_space(self):
        plan = SimpleNamespace(scale=np.array([.5,2.,1.]))
        parent = np.array([1.,1.,0.])
        rows = [[0,1,0],[0,0,1],[1,1,0],[2,2,0],[0,0,0]]
        edit, _ = restore_joint(parent,rows,[-.1,1],[.5,.9],[True,False],plan)
        np.testing.assert_allclose(np.array(rows[2:]) @ (edit-parent),0,atol=3e-7)
        self.assertGreater(edit[2],.1)
        self.assertLessEqual(np.linalg.norm(edit/plan.scale),np.linalg.norm(parent/plan.scale))

    def test_no_free_radius_cannot_move_a_protected_comparison(self):
        rows = [[1,0],[0,1],[1,0]]
        self.assertIsNone(restore_joint([1,0],rows,[-.1,1],[.5,.99],[True,False]))
