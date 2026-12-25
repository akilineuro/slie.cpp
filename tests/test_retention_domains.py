import unittest

from slie_cpp.evaluation.domains import summarize


class DomainCounts(unittest.TestCase):
    def test_equal_totals_hide_loss_and_gain(self):
        data = summarize(
            ("a", "b", "a", "c", "c", "c"),
            [True, False, False, True, True, False],
            [False, True, False, True, True, False],
        )
        self.assertEqual(data["a"]["losses"], 1)
        self.assertEqual(data["a"]["coverage"], "single")
        self.assertEqual(data["b"]["gains"], 1)
        self.assertEqual(data["b"]["coverage"], "none")
        self.assertEqual(data["c"]["coverage"], "multiple")
        self.assertEqual(data["c"]["kept"], 2)

    def test_incomplete_grades(self):
        for before, after in [([], []), ([True], []), ([True], [1]), ([0], [False])]:
            with self.assertRaises(ValueError):
                summarize(("a",), before, after)
