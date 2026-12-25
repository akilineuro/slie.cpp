import unittest

try:
    import numpy as np
    from slie_cpp.margin_repair import halfspaces, joint_projection
except ImportError:
    np = None


@unittest.skipIf(np is None, "offline fit environment required")
class MarginTests(unittest.TestCase):
    def test_inactive_constraint(self):
        k = np.array([[1.0, 0.5], [0.5, 1.0]])
        w = halfspaces(k, [1.0, 0.1])
        np.testing.assert_allclose(w, [1.0, 0.0], atol=1e-6)

    def test_joint_gap_and_guard(self):
        x = np.array([[1.0, 1.0], [1.0, 0.0]])
        v = np.array([[1.0, -1.0], [-1.0, 1.0]])
        d = joint_projection(x, v, [2.0, 0.0], np.eye(2))
        np.testing.assert_allclose((v @ d @ x.T).diagonal(), [2.0, 0.0], atol=1e-5)

    def test_infeasible_and_nan(self):
        for k in (np.array([[1.0, -1.0], [-1.0, 1.0]]), np.eye(2) * np.nan):
            with self.assertRaises(ValueError):
                halfspaces(k, [1.0, 1.0], sweeps=10)

    def test_closed_form(self):
        d = joint_projection([[1.0, 1.0]], [[1.0]], [1.0], np.diag([1.0, 3.0]))
        np.testing.assert_allclose(d, [[0.25, 0.75]])

    def test_reference_and_prompt_integrity(self):
        from experiments.phase_j_capture import expressions, grade, prefix
        from experiments.phase_j_contrasts import tasks
        from experiments.phase_j_unseen import tasks as new_tasks

        original = list(tasks())
        novel = list(new_tasks())
        self.assertEqual(len({t[-1] for t in original + novel}), 128)
        for t in original + novel:
            for expr in expressions(t):
                self.assertTrue(
                    grade(
                        "fresh",
                        {"task": t, "raw": (" " + expr + "\n\n").encode().hex()},
                    )
                )
        self.assertEqual(prefix([1, 2], [1, 2, 3]), 2)
        self.assertEqual(prefix([1, 2], [1, 3]), 1)
