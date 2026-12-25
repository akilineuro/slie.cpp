import unittest

from slie_cpp.balanced_replay import ReplayPair, select_groups


class BalancedReplayTest(unittest.TestCase):
    def test_order_and_missing_groups(self):
        groups = dict(enumerate("aabacbcd"))
        expected = ReplayPair((0, 5, 6), (0, 3, 5), ("d",))
        for ids in (list(range(7)), tuple(reversed(range(7)))):
            self.assertEqual(select_groups(groups, ids, capacity=3), expected)
        with self.assertRaises(ValueError):
            select_groups(groups, list(range(7)), capacity=2)

    def test_control_can_match(self):
        self.assertEqual(select_groups({9:"g"}, [9], capacity=4), ReplayPair((9,), (9,), ()))

    def test_reject_invalid_manifest(self):
        for groups in (None, {}, {True:"a"}, {-1:"x"}, {2**63:"b"}, {0:3}, {0:""}, {0:"x"*129}):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                select_groups(groups, list(groups or {}), capacity=2)

    def test_reject_invalid_selection(self):
        for ids in ([], None, [False], [0,0], [0.0], [2], [[1]], {1}):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                select_groups({0:"x",1:"y"}, ids, capacity=2)
        for size in (0, True, 65537, "1"):
            with self.subTest(size=size), self.assertRaises(ValueError):
                select_groups({0:"x"}, [0], capacity=size)
