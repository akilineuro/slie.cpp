import unittest

from experiments.acquisition_review import contrast, design

try:
    import numpy as np
except ImportError:
    np = None


class Trial(unittest.TestCase):
    def test_transfer_needs_distinct_answers(self):
        spec = design()
        rows = [*spec["retention"], *spec["transfer"]]
        prompts = {p for p,_ in rows}
        self.assertEqual(len(prompts), 8)
        for group in spec["training"]:
            self.assertFalse(prompts.intersection(p for p, _, _ in group))
        for a, b in zip(spec["transfer"][::2], spec["transfer"][1::2], strict=True):
            self.assertNotEqual(a[1], b[1])
        self.assertEqual(contrast([[False,True], [False,False]]*2), [])
        self.assertEqual(contrast([[False,True], [True,True]]*2), [0, 1])
        self.assertEqual(contrast([[True,True]]*4), [])

    @unittest.skipIf(np is None, "requires numpy")
    def test_projection_keeps_all_guard_equations(self):
        from slie_cpp.isolation import project_repairs
        a = np.array([[2., 4., 1.], [0., 1., 0.], [2., 0., 1.], [0., 2., 0.]])
        mask = np.array([True, False, True, False])
        out, details = project_repairs(a, mask)
        self.assertEqual(details["rank"], 1)
        np.testing.assert_array_equal(out[~mask], a[~mask])
        np.testing.assert_allclose(out[mask] @ a[~mask].T, 0, atol=1e-10)
        np.testing.assert_array_equal(out[mask, 0], a[mask, 0])
        self.assertEqual(a[0,1], 4.)
        for bad in ([1, 0, 1, 0], [False]*4, [True]*4, [True, False]):
            with self.assertRaises(ValueError):
                project_repairs(a, bad)
        a[0] = a[1]
        with self.assertRaisesRegex(ValueError, "independent"):
            project_repairs(a, mask)
