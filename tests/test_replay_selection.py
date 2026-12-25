import unittest

from slie_cpp.replay_selection import select_positions


class SelectionTests(unittest.TestCase):
    def test_refit(self):
        a = {1:"pass",2:"pass",3:"wrong"}
        b = {1:"unsupported",2:"pass",3:"pass"}
        first = select_positions(a,b,{1:([5,6],[5,7])},budget=2)
        self.assertFalse(first.stable)
        second = select_positions(a,b,{1:([5,6],[8])},first.positions,budget=2)
        self.assertEqual(second.positions,((1,0),(1,1)))
        self.assertEqual(second.added,((1,0),))
        self.assertTrue(select_positions(a,a,{},second.positions,budget=2).stable)

    def test_refuse_partial_or_stalled_refit(self):
        a,b = {1:"pass"},{1:"wrong"}
        for traces in ({},{1:([1],[1,2])},{1:([1],[1])},{1:([1],[-1])},
                       {True:([1],[2])},{1:([True],[2])}):
            with self.assertRaises(ValueError):
                select_positions(a,b,traces,budget=2)
        for positions,budget in (((),0),(((1,0),),2),(((2,0),),2),(((1,1),(1,1)),3)):
            with self.assertRaises(ValueError):
                select_positions(a,b,{1:([1],[2])},positions,budget=budget)
        with self.assertRaises(ValueError):
            select_positions(b,a,{},budget=1)
