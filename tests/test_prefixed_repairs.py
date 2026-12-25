import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from slie_cpp.prefixed_repairs import expand


class PrefixedRepairs(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(
            encoded=((9,), (1,), (2,), (3,), (4,), (9, 1), (9, 2), (9, 3), (9, 4)),
            targets=((5, 6, 7),) * 4,
            plain_lengths=(0, 3, 0, 0),
            protected=(1, 0, 3, 0),
        )
        self.rows = [
            {"x": [1], "target": 5, "repair": True},
            {"x": [9, 1], "target": 5, "repair": False},
        ]
        self.openings = {i: False for i in (0, 1, 2, 4, 5, 6)}
        self.trace = [[(5, 5, 0.2), (6, 9, 1.0), (7, 0, 1.0)]]
        self.check = Mock()
        self.score = self.enterContext(
            patch("slie_cpp.prefixed_repairs.scores", return_value=self.trace)
        )

    def expand(self):
        return expand(None, None, self.ctx, self.rows, self.openings, self.check)

    def test_only_verified_misses_in_approved_repair(self):
        result = self.expand()
        self.assertEqual(
            result,
            [
                {"x": [9, 1, 5], "target": 6, "repair": True},
                {"x": [9, 1, 5, 6], "target": 7, "repair": True},
            ],
        )
        self.assertEqual(self.check.call_count, 3)
        for call in self.score.call_args_list:
            self.assertEqual(call.args[1], [([9, 1], [5, 6, 7])])

    def test_no_unverified_rows(self):
        self.openings.pop(4)
        self.assertFalse(self.expand())
        self.score.assert_not_called()
        self.openings[4] = False
        self.rows[0]["target"] = 8
        with self.assertRaisesRegex(PermissionError, "unbound"):
            self.expand()

    def test_reject_drift_and_collision(self):
        self.score.side_effect = [self.trace, [[(5, 5, 0.2), (6, 6, 1.0), (7, 0, 1.0)]]]
        with self.assertRaisesRegex(PermissionError, "unstable"):
            self.expand()
        self.score.side_effect = None
        self.ctx.protected = (0, 0, 3, 0)
        with self.assertRaisesRegex(PermissionError, "disagrees"):
            self.expand()
        self.ctx.protected = (1, 0, 3, 0)
        self.rows.append({"x": [9, 1, 5], "repair": False})
        with self.assertRaisesRegex(PermissionError, "overlapping"):
            self.expand()

    def test_revocation_and_cost_limits(self):
        for limit in ("_MAX_DECISIONS", "_MAX_PREFIX_TOKENS"):
            with (
                patch("slie_cpp.prefixed_repairs." + limit, 3),
                self.assertRaisesRegex(PermissionError, "budget"),
            ):
                self.expand()
        self.score.assert_not_called()
        self.check.side_effect = [None, PermissionError("withdrawn")]
        with self.assertRaisesRegex(PermissionError, "withdrawn"):
            self.expand()
        self.score.assert_called_once()
