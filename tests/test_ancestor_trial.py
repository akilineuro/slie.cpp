import unittest
from types import SimpleNamespace
from unittest.mock import patch

from slie_cpp.guard_audit import native_decisions

from experiments.ancestor_eval import execute, grade
from experiments.ancestor_report import paired, verify_results
from experiments.ancestor_trial import panels


class Staggered:
    def __init__(self):
        self.index = 0
        self.n = 0

    def submit(self, text, limit):
        self.index += 1
        return self.index

    def tick(self):
        self.n += 1
        if self.n == 1:
            return []
        return [
            SimpleNamespace(
                id=self.n - 1,
                cached_tokens=64,
                prompt_tokens=70,
                generated=1,
                token=42,
                piece=b" Yes",
                finish="length",
            )
        ]


class AncestorTrial(unittest.TestCase):
    @patch("slie_cpp.guard_audit.scores")
    def test_native_guard(self, score):
        score.return_value = [[(4, 4, 0.3)], [(7, 9, 1.2)]]
        inputs = [{"x": [1], "target": 4}, {"x": [2], "target": 7}]
        rows = native_decisions(None, inputs, None)
        self.assertEqual(
            rows,
            [
                dict(inputs[0], repair=False, guard="behavior"),
                dict(inputs[1], repair=True),
            ],
        )
        with self.assertRaises(ValueError):
            native_decisions(None, rows, None)
        score.return_value = [[(5, 5, 0.1)], [(7, 9, 1.2)]]
        with self.assertRaises(ValueError):
            native_decisions(None, inputs, None)

    def test_panel(self):
        groups = panels()
        flat = [x for rows in groups.values() for x, y in rows]
        self.assertEqual(len(flat), 84)
        self.assertEqual(len(flat), len(set(flat)))
        for group, rows in groups.items():
            if group.startswith(("A_", "B_")):
                self.assertEqual([y for _, y in rows], [" Yes", " No"] * 4)

    def test_admission(self):
        items = [("first", "a", 70), ("second", "b", 70)]
        self.assertEqual(
            execute(Staggered(), items, 1, 64),
            {key: ([42], b" Yes") for key, _, _ in items},
        )
        with self.assertRaises(ValueError):
            execute(Staggered(), items, 1, 0)

    def test_grading(self):
        a = grade([1, 2], b" Yes, as expected.", 1, " Yes")
        self.assertTrue(a["first"])
        self.assertFalse(a["line"])
        self.assertTrue(grade([1, 3], b" Yes\nExtra", 1, " Yes")["line"])
        b = grade([4], b" No", 1, " Yes")
        comparison = paired([a, b, a, b], [a, a, b, b], "first", True)
        self.assertEqual(
            comparison,
            {
                "total": 4,
                "correct": 2,
                "gains": [1],
                "losses": [2],
                "complete_pairs": 1,
            },
        )
        for after in ([a], [a, a, a]):
            with self.assertRaises(ValueError):
                paired([a, b], after, "first", True)

    def test_reject_changed_grade(self):
        data = {
            "cases": {"test": [["q", " Yes"]]},
            "encoded": {"plain": {"test": [{"target": 1}]}},
            "decode": 2,
        }
        result = {
            "protocol": "abc",
            "model": "xyz",
            "mode": "plain",
            "records": {"test": [grade([1], b" Yes", 1, " Yes")]},
        }
        verify_results(data, result, "plain", "abc", "xyz")
        result["records"]["test"][0]["line"] = False
        with self.assertRaises(ValueError):
            verify_results(data, result, "plain", "abc", "xyz")
