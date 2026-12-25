import unittest

from slie_cpp.rehearsal import plan_replay
from slie_cpp.line_replay import line_margins,same_completed_line


class RehearsalTests(unittest.TestCase):
    def setUp(self):
        self.old = {0:"pass",1:"wrong",2:"unsupported"}
        self.new = {0:"pass",1:"pass",2:"wrong"}
        self.gaps = {1:[0.3,0.2,0.2],0:[0.,1.]}

    def test_earliest_tie_and_prior_position(self):
        plan = plan_replay(iter([self.old,self.new]),self.gaps,((0,0),),capacity=1)
        self.assertEqual(plan.versions,2)
        self.assertEqual(plan.acquired,(1,))
        self.assertEqual(plan.weakest,((0,0),(1,1)))
        self.assertEqual(plan.added,((1,1),))

    def test_unrecovered_failures_block_replay(self):
        for history in ([],[self.new,self.old],[self.new,{0:"pass"}],[{False:"pass"}],
                        [{0:"pending"}],[{0:"wrong"}]):
            with self.assertRaises(ValueError):
                plan_replay(history,self.gaps,capacity=10)
        restored = plan_replay([self.new,self.old,self.new],self.gaps,capacity=2)
        self.assertEqual(restored.acquired,())

    def test_inputs_and_budget(self):
        for previous in (((0,0),(0,0)),((2,0),),((0,2),),((True,1),)):
            with self.assertRaises(ValueError):
                plan_replay([self.new],self.gaps,previous,capacity=2)
        for invalid in ({0:[1]},{0:[1],1:[]},{0:[True],1:[1]},{0:[1],1:[-1]},
                        {0:[float("nan")],1:[1]},{0:[1],1:[float("inf")]}):
            with self.assertRaises(ValueError):
                plan_replay([self.new],invalid,capacity=2)
        with self.assertRaises(ValueError):
            plan_replay([self.new],self.gaps,capacity=1)

    def test_first_line_requires_both_terminators(self):
        self.assertTrue(same_completed_line(b"]\n",b"]\n\n"))
        for rival in (b"",b"]",b":\n",b"] \n"):
            self.assertFalse(same_completed_line(b"]\n",rival))
        decisions = {0:[(b"x",b"y"),(b"]\n",b"]\n\n")],1:[(b"\n",b"\n\n")]}
        self.assertEqual(line_margins({0:[1,.1],1:[0]},decisions),{0:[1],1:[0]})
        with self.assertRaises(ValueError):
            line_margins({0:[1,.1]},{0:list(reversed(decisions[0]))})
        with self.assertRaises(ValueError):
            line_margins({0:[1]},decisions)
