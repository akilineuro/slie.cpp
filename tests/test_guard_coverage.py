import tempfile
import time
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_coverage import check_bank, coverage
from slie_cpp.planning_guards import PlanningBank, stratified
from slie_cpp.profile_inputs import advance, binding, initial


class Coverage(unittest.TestCase):
    def test_scope_order_and_reserved_inputs(self):
        parent = "31" * 32
        prefixes = ((5,), (6, 7), (2,))
        state = initial(parent)
        for tokens in prefixes:
            state = advance(state, tokens)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bank.npz"
            with zipfile.ZipFile(path, "w") as f:
                f.comment = binding(state, len(prefixes))
            bank = PlanningBank(
                "public", parent, sha(path), prefixes, 1, time.time() + 30, True
            )
            check_bank(bank, "public", parent, path, [[4]])
            for invalid in [
                replace(bank, consent=False),
                replace(bank, scope="elsewhere"),
                replace(bank, expires=0),
                replace(bank, prefixes=prefixes[::-1]),
            ]:
                with self.assertRaises(PermissionError):
                    check_bank(invalid, "public", parent, path, [])
            for prefix in prefixes:
                with self.assertRaises(PermissionError):
                    check_bank(bank, "public", parent, path, [list(prefix)])
            path.write_bytes(b"changed")
            with self.assertRaises(PermissionError):
                check_bank(bank, "public", parent, path, [])

    def test_strata_ties_and_finite(self):
        self.assertEqual(stratified([1, 1, 3, 4, 4], 2), [0, 3])
        for risk, limit in [([1], 2), ([1], 0), ([], 1), ([float("nan")], 1)]:
            with self.assertRaises(ValueError):
                stratified(risk, limit)

    def test_warning_counts(self):
        self.assertEqual(
            coverage(5, [0, 1], [1, 2, 3]), {"covered": 1, "missed": 2, "unchanged": 1}
        )
        self.assertEqual(
            coverage(5, [], []), {"covered": 0, "missed": 0, "unchanged": 0}
        )
        for bad in [[0, 0], [-1], [5], [True]]:
            with self.assertRaises(ValueError):
                coverage(5, bad, [])
            with self.assertRaises(ValueError):
                coverage(5, [], bad)

    def test_clustered_warnings(self):
        from slie_cpp.guard_coverage import prioritize_warnings

        risks = [1, 3, 2, -2, -1, -3, -4, -6, -7]
        self.assertEqual(prioritize_warnings(risks, [0, 1, 2], 3), [0, 1, 2])
        self.assertEqual(prioritize_warnings(risks, [0, 1], 3), [0, 1, 4])
        self.assertEqual(prioritize_warnings(risks, [0, 1, 2, 3], 2), [1, 2])
        with self.assertRaises(ValueError):
            prioritize_warnings(risks, [1, 1], 2)

    def test_uneven_slices_never_duplicate_or_overrun(self):
        from slie_cpp.guard_coverage import prioritize_warnings

        for n in range(1, 30):
            values = list(range(n))
            for limit in range(1, n + 1):
                self.assertEqual(
                    prioritize_warnings(values, [], limit), stratified(values, limit)
                )
                warnings = values[::3]
                picks = prioritize_warnings(values, warnings, limit)
                self.assertEqual(len(picks), limit)
                self.assertEqual(len(set(picks)), limit)
                self.assertTrue(set(warnings[-limit:]) <= set(picks))
