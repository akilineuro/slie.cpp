"""Optional NumPy and MLX checks for offline native correction."""

import unittest

import numpy as np
from slie_cpp.directions import revise_decisions

from experiments.revision_capture import rivals


class Revision(unittest.TestCase):
    def test_native_drift_overrides_wrong_sign(self):
        # Along the observed direction the margin fell from 2 to -2,
        # despite a positive local derivative. Retaining half permits 25%.
        edited, stats = revise_decisions([4.0], [[100.0]], [2.0], [-2.0])
        np.testing.assert_array_equal(edited, [1.0])
        self.assertEqual(stats["initial_violations"], 1)
        self.assertAlmostEqual(stats["norm_fraction"], 0.25)
        self.assertEqual(edited.dtype, np.float32)

    def test_orthogonal_components_preserved(self):
        # The secant changes [0,1] to [-1,1] and projects [2,0] to [1.25,.75].
        edited, _ = revise_decisions([2.0, 0.0], [[0.0, 1.0]], [1.0], [-1.0])
        np.testing.assert_allclose(edited, [1.25, 0.75])
        other, _ = revise_decisions([2.0, 0.0], [[9.0, 1.0]], [1.0], [-1.0])
        np.testing.assert_array_equal(other, edited)

    def test_no_disturbance(self):
        delta = np.array([0.07, -0.21], dtype=np.float32)
        edited, info = revise_decisions(
            delta, [[100.0, -1.0], [0.0, 0.0]], [1.0, 0.0], [0.6, 0.2]
        )
        np.testing.assert_array_equal(edited, delta)
        self.assertEqual(info["relative_correction"], 0.0)

    def test_nonexpansion_and_stored_clearance(self):
        rng = np.random.default_rng(91)
        for _ in range(24):
            delta = rng.normal(size=12).astype(np.float32)
            jac = rng.normal(size=(6, 12))
            old = rng.uniform(0.1, 2.0, size=6)
            new = rng.normal(size=6)
            edited, _ = revise_decisions(delta, jac, old, new)
            step = delta.astype(float)
            self.assertLessEqual(
                np.linalg.norm(edited.astype(float)), np.linalg.norm(step)
            )
            alpha = step @ edited / (step @ step)
            gaps = old + alpha * (new - old) + jac @ (edited - alpha * step)
            self.assertTrue((gaps >= 0.5 * old - 1e-5).all())

    def test_bad_constraints(self):
        for args in [
            ([], [[]], [1.0], [0.0]),
            ([0.0], [[1.0]], [1.0], [1.0]),
            ([1.0], [[np.nan]], [1.0], [1.0]),
            ([1.0], [[1.0]], [-1.0], [1.0]),
            ([1.0], [[1.0]], [1.0], [np.inf]),
            ([1.0], [[1.0]], [1.0], []),
            ([1.0], [[1.0, 2.0]], [1.0], [1.0]),
        ]:
            with self.assertRaises(ValueError):
                revise_decisions(*args)
        with self.assertRaises(ArithmeticError):
            revise_decisions([1.0], [[1.0]], [0.0], [-1.0])

    def test_new_rivals_and_eroded_leads(self):
        before = np.array([9.0, 8.0, 7.0, 1.0, 0.0])
        current = np.array([6.0, 2.0, 3.0, 7.0, 5.0])
        winner, other, old, new = rivals(before, current)
        self.assertEqual(winner, 0)
        self.assertEqual(other, [3, 4])
        np.testing.assert_array_equal(old, [8.0, 9.0])
        np.testing.assert_array_equal(new, [-1.0, 1.0])
        self.assertEqual(
            rivals(before, np.array([0.0, 1.0, 2.0, 3.0, 4.0]))[1], [4, 3, 1, 2]
        )
        with self.assertRaises(ValueError):
            rivals(before, current[:-1])
        with self.assertRaises(ValueError):
            rivals(before, np.full(5, np.nan))


class Report(unittest.TestCase):
    def test_two_equal_scores_can_hide_gains_and_losses(self):
        from experiments.revision_report import compare

        old = [True, False, False, True]
        first = [False, True, False, True]
        outcome = [True, False, True, False]
        stats = compare(old, first, outcome)
        for key in ("correct", "parent", "proposal"):
            self.assertEqual(stats[key], 2)
        for key in ("recovered", "gains", "new_losses", "dropped_gains", "losses"):
            self.assertEqual(stats[key], 1)
        self.assertEqual(stats["retained_gains"], 0)
        with self.assertRaises(ValueError):
            compare(old, first, outcome[:-1])
        with self.assertRaises(ValueError):
            compare(old, first, [0, 1, 0, 1])

    def test_rejects_replaced_coordinates(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from slie_cpp.evaluation.engine import sha

        from experiments import revision_report as report

        with TemporaryDirectory() as tmp, patch.object(report, "ROOT", Path(tmp)):
            root = Path(tmp)
            edits = root / "test" / "edits"
            edits.mkdir(parents=True)
            selection = edits.parent / "selection.json"
            selection.write_text(json.dumps({"mask": {"sample": [1, 2]}}))
            src = root / "test.npz"
            np.savez(src, proposal=[3.0, 4.0], selection=sha(selection))
            np.asarray([0, 3, 4], dtype="<f4").tofile(edits / "sample.bin")
            manifest = {}
            for kind in ("revised", "scaled"):
                key = "test-" + kind
                path = root / key / "edits"
                path.mkdir(parents=True)
                np.asarray([0, 1.5, 2], dtype="<f4").tofile(path / "sample.bin")
                manifest[key] = {
                    "coordinates": 2,
                    "norm": 2.5,
                    "revision": {"norm_fraction": 0.5},
                    "constraints": sha(src),
                }
            report.validate_edit(root, "test", manifest)
            np.asarray([1.5, 0, 2], dtype="<f4").tofile(
                root / "test-revised/edits/sample.bin"
            )
            with self.assertRaisesRegex(ValueError, "mask"):
                report.validate_edit(root, "test", manifest)

    def test_format_diagnostic_preserves_strict_grade(self):
        from experiments.ancestor_eval import grade
        from experiments.revision_report import continuation_counts

        cases = {"cases": {"sample": [("prompt", " Yes")] * 5}}
        items = [
            grade([token], s, 1, " Yes")
            for token, s in [
                (1, b" Yes\nmore"),
                (1, b" Yes."),
                (1, b" Yes, because"),
                (2, b" No"),
                (1, b" yes"),
            ]
        ]
        self.assertEqual(
            continuation_counts(cases, {"sample": items}),
            {
                "exact": 1,
                "punctuation": 1,
                "extra_text": 1,
                "wrong_first": 1,
                "other": 1,
            },
        )
        self.assertEqual(sum(item["line"] for item in items), 1)
