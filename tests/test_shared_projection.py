"""Synthetic checks for a shared internal matrix correction."""
import unittest
try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires numerical training environment")
class SharedProjection(unittest.TestCase):
    def test_shared_matrix_obeys_guards_and_both_targets(self):
        from slie_cpp.shared_projection import solve
        jac = np.array([[[1,1,0],[1,0,0]],[[1,0,0],[1,0,-1]]],dtype=float)
        anchors = np.array([[2,0,0],[4,0,0]])
        update,report = solve(jac,[2,3],anchors)
        np.testing.assert_allclose(update,[[0,2,0],[0,0,-3]],atol=1e-7)
        np.testing.assert_array_equal(anchors@update.T,0)
        self.assertEqual(report["input_rank"],1)
        self.assertEqual(report["protected_positions"],2)
        self.assertEqual(update.dtype,np.float32)

    def test_conflict_does_not_override_protection(self):
        from slie_cpp.shared_projection import solve
        with self.assertRaises(ArithmeticError):
            solve([[[1,0]]],[2],[[1,0]])
        with self.assertRaises(ValueError):
            solve([[[1,0]]],[2],np.eye(2))

    def test_nonfinite_or_wrong_shape_rejected(self):
        from slie_cpp.shared_projection import solve
        for grad in ([[1,2]],[[[1,2,3]]],[[[1,np.nan]]]):
            with self.assertRaises(ValueError):
                solve(grad,[1],[[0,1]])
