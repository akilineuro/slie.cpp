"""Scope checks for offline contrastive selection."""

import unittest
from slie_cpp.selection_groups import alternatives


class Groups(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(repair=i != 5, target=t) for i, t in enumerate([3, 7, 3, 9, 10, 6])
        ]

    def test_disjoint(self):
        self.assertEqual(alternatives(self.rows, None), {})
        expected = {0: [7], 1: [3], 2: [7], 3: [10], 4: [9]}
        self.assertEqual(alternatives(self.rows, [[1, 0, 2], [3, 4]]), expected)
        self.assertEqual(alternatives(self.rows, [[4, 3], [2, 0, 1]]), expected)

    def test_invalid(self):
        for groups in (
            [],
            True,
            [0],
            [[1]],
            [[0, 0, 1]],
            [[0, 1], [1, 2]],
            [[0, 2]],
            [[0, 5]],
            [[0, 6]],
            [[0, -1]],
            [[True, 0]],
            [[1.0, 0]],
        ):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                alternatives(self.rows, groups)
