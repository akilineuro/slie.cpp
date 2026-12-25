import unittest
from slie_cpp.evaluation.continuation import paired_content


class Diagnostics(unittest.TestCase):
    table = {1: (False, b"a"), 2: (False, b"\n"), 3: (False, b"b\n"), 4: (True, b"")}

    def test_gains(self):
        report = paired_content(
            [[True, False], [False, False], [True, True]],
            [[True, True], [True, True], [False, True]],
            [[1, 2], [1, 4], [1, 2]],
            self.table,
        )
        self.assertEqual(report["stop_only_gains"], [0])
        self.assertEqual(report["new_content_gains"], [1])
        self.assertEqual(report["content"]["lost"], [2])
        self.assertEqual(report["exact"]["lost"], [2])
        self.assertEqual(report["conditional_stop"]["gained"], [0, 1])

    def test_fused_ending_does_not_claim_content_or_stop(self):
        report = paired_content(
            [[True, False], [True, False]],
            [[True, True], [True, True]],
            [[1, 3], [1, 2]],
            self.table,
        )
        self.assertEqual(report["fused_gains"], [0])
        self.assertEqual(report["stop_only_gains"], [1])
        self.assertEqual(report["conditional_stop"]["gained"], [1])
        self.assertEqual(report["content"]["count"], 1)
        self.assertEqual(report["exact"]["correct"], 2)

    def test_no_implied_stops(self):
        trace = [[True, True]]
        for seq in ([[1, 1]], [[1]], [], [[1, 2], [1, 2]]):
            with self.assertRaises((ValueError, PermissionError)):
                paired_content(trace, trace, seq, self.table)
        with self.assertRaises(ValueError):
            paired_content([[1, 0]], trace, [[1, 2]], self.table)
