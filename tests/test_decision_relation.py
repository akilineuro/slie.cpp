from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

from slie_cpp.decision_relation import bind, measure
from slie_cpp.deployment import Repair


class RelationTests(TestCase):
    def setUp(self):
        self.records = [
            Repair("public", 1e12, 1, (10, 2, 7), True, True, True, True),
            Repair(
                "public", 1e12, 1, (11, 2, 1), True, True, True, True, replay_only=True
            ),
        ]
        self.rows = [
            {"x": [10], "target": 2, "repair": False, "guard": "confidence"},
            {"x": [10, 2], "target": 7, "repair": True},
            {"x": [11], "target": 2, "repair": False, "guard": "confidence"},
            {"x": [11, 2], "target": 1, "repair": False, "guard": "confidence"},
        ]
        self.traces = [[(7, 1, 8)], [(1, 1, 1)], [(1, 1, 1)], [(7, 1, 10)]]

    @patch("slie_cpp.decision_relation.scores")
    def test_positive_total_can_hide_constant_preference(self, score):
        score.return_value = self.traces
        result = measure(None, None, self.records, self.rows, Mock())
        self.assertEqual(score.call_count, 2)
        self.assertEqual(
            score.call_args.args[1],
            [([10, 2], [7]), ([10, 2], [1]), ([11, 2], [1]), ([11, 2], [7])],
        )
        self.assertEqual(result["batch"], result["serial"])
        self.assertEqual(result["batch"]["sum"], 2)
        self.assertFalse(result["batch"]["both_preferred"])

    def test_invalid_binding(self):
        left, right = self.records
        for records, rows in [
            ([right, left], self.rows),
            ([left, replace(right, scope="other")], self.rows),
            ([left, replace(right, replay_only=False)], self.rows),
            (self.records, self.rows[:-1]),
            (self.records, self.rows + [self.rows[0]]),
            (self.records, self.rows[:-1] + [dict(self.rows[-1], guard="changed")]),
            (
                [left, replace(right, ids=(11, 2, 7))],
                self.rows[:-1] + [dict(self.rows[-1], target=7)],
            ),
        ]:
            with self.assertRaises(ValueError):
                bind(records, rows)

    @patch("slie_cpp.decision_relation.scores")
    def test_withdrawal(self, score):
        score.return_value = self.traces
        with self.assertRaises(PermissionError):
            measure(
                None,
                None,
                self.records,
                self.rows,
                Mock(side_effect=[None, None, PermissionError]),
            )
        score.assert_called_once()

    @patch("slie_cpp.decision_relation.scores")
    def test_winner_changed(self, score):
        score.side_effect = [self.traces, [[(7, 7, 0)]] + self.traces[1:]]
        with self.assertRaises(PermissionError):
            measure(None, None, self.records, self.rows, Mock())
