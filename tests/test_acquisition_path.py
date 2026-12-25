import unittest

from slie_cpp.acquisition import choose_path, transfer_score


class AcquisitionPath(unittest.TestCase):
    def test_both_subjects(self):
        self.assertEqual(transfer_score(4, (100, -2)), -1)
        self.assertIsNone(transfer_score(0, (0, 0)))
        for pair in [(1,), (float("inf"), 1)]:
            with self.assertRaises(ValueError):
                transfer_score(1, pair)

    def test_worst_condition(self):
        plain = {"a": 100, "b": 3, "c": 2, "d": 2}
        header = {"a": -1, "b": 1, "c": 2, "d": None}
        self.assertEqual(choose_path([plain, header]), ["c", "b"])
        self.assertEqual(choose_path([{"a": 0}]), [])

    def test_missing_measurements(self):
        for panels in [[], [{}], [{"a": 1}, {"b": 1}], [{"a": float("nan")}]]:
            with self.assertRaises(ValueError):
                choose_path(panels)
