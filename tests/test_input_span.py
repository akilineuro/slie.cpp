import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class Span(unittest.TestCase):
    def test_multiple_inputs_and_duplicate_guards(self):
        from slie_cpp.input_span import constrained_factors

        rng = np.random.default_rng(219)
        g = rng.normal(size=(5, 16))
        x = rng.normal(size=(2, 16))
        y = rng.normal(size=(2, 8)).astype("f")
        block, stats = constrained_factors(np.vstack((g, g)), x, y, budget=96)
        self.assertEqual(stats["remaining"], 11)
        self.assertEqual(block.size, 96)
        self.assertEqual(block.dtype, np.dtype("<f4"))
        a, b = np.split(block.astype(float), [16], axis=1)
        np.testing.assert_allclose((g @ a.T) @ b, 0, atol=1e-12)
        np.testing.assert_allclose((x @ a.T) @ b, y, atol=1e-12)
        self.assertGreater(stats["single_fp32_response"], 1e-10)
        self.assertLess(stats["guard_response"], 1e-12)

    def test_refusals(self):
        from slie_cpp.input_span import constrained_factors

        g = np.eye(8)[:3]
        x = np.eye(8)[3:5]
        y = np.ones((2, 4))
        for guards, inputs, changes, limit in [
            (np.eye(8), x, y, 48),
            (g, g[:2], y, 48),
            (g, x[[0, 0]], y, 48),
            (g, x, y, 47),
            (g, x, np.zeros_like(y), 48),
            (g, x, y * np.nan, 48),
            (g, x, y[:1], 48),
            (g[:, :7], x, y, 48),
            (g[:0], x, y, 48),
        ]:
            with self.assertRaises(ValueError):
                constrained_factors(guards, inputs, changes, budget=limit)

    def test_signed_subject_interference(self):
        from slie_cpp.input_span import subject_response

        a = np.eye(6)
        b = np.zeros_like(a)
        probes = np.array(
            [[0.5, -0.3, 0.3, 0.1, -0.1, 0], [0, 0, 0, 0, 0.9, 0], [0, 0, -1, 0, 0, 0]]
        )
        matrix, gaps = subject_response(a, b, probes, 3)
        np.testing.assert_allclose(matrix[0], [0.6, -0.4, 0.3])
        np.testing.assert_allclose(gaps, [-0.1, 0.9, -1])
        for panel, n in (
            (probes[:2], 3),
            (probes, 1),
            (probes, True),
            (probes[:, :5], 3),
            (np.full_like(probes, np.inf), 3),
        ):
            with self.assertRaises(ValueError):
                subject_response(a, b, panel, n)

    def test_transfer_is_never_an_anchor(self):
        from slie_cpp.input_span import protected_inputs, subject_response

        guard = np.eye(7)[0:1]
        train = np.eye(7)[1:5]
        high, low, stats = protected_inputs(guard, train)
        self.assertEqual(stats["remaining"], 6)
        for rows, expected in [
            (train, [1] * 4),
            (train[[1, 0, 3, 2]], [-1] * 4),
            (np.tile(guard, (4, 1)), [0] * 4),
        ]:
            _, gaps = subject_response(high, low, rows, 2)
            np.testing.assert_allclose(gaps, expected)

    def test_invariance_and_compact_export(self):
        from slie_cpp.input_span import (
            constrained_factors,
            protected_inputs,
            subject_response,
        )

        eye = np.eye(12)
        g = eye[:2]
        subjects = eye[2:5]
        variants = np.stack(
            [subjects, subjects + eye[5:8], subjects + eye[8:11], subjects]
        )
        high, low, _ = protected_inputs(g, variants)
        unseen = subjects + 2 * eye[8:11] - 3 * eye[5:8] + eye[1]
        matrix, gaps = subject_response(high, low, unseen, 3)
        np.testing.assert_allclose(matrix, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(gaps, 1, atol=1e-12)
        y = np.arange(18).reshape(3, 6)
        block, stats = constrained_factors(g, variants, y, budget=108)
        self.assertEqual(stats["elements"], 108)
        a, b = np.split(block.astype(float), [12], axis=1)
        for panel in [*variants, unseen]:
            np.testing.assert_allclose((panel @ a.T) @ b, y, atol=1e-12)
        np.testing.assert_allclose((g @ a.T) @ b, 0, atol=1e-12)
        with self.assertRaises(ValueError):
            constrained_factors(g, variants, y, budget=107)

    def test_conflicting_subject_bindings_are_refused(self):
        from slie_cpp.input_span import protected_inputs

        g = np.eye(8)[:1]
        x = np.eye(8)[1:4]
        for bank in ([x, x[::-1]], [x], [x[:1], x[:1]], [x, x * np.nan]):
            with self.assertRaises(ValueError):
                protected_inputs(g, bank)
