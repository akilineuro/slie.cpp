"""A matched aggregate cannot erase a regression or substitute for composition."""
from copy import deepcopy
import unittest

from experiments.replay_successor_audit import assess


class SuccessorReview(unittest.TestCase):
    def setUp(self):
        self.groups = {k:[0,1] for k in ("A","B","B_new","B_wording","retention","combine")}
        self.parent = {}
        self.child = {}
        for mode in ("plain","cached"):
            self.parent[mode] = {k:[[False,False],[False,False]] for k in self.groups}
            self.parent[mode].update(calibration=[1],retention=[[True,True],[False,False]])
            self.child[mode] = deepcopy(self.parent[mode])
            for group in ("B","B_new","B_wording","combine"):
                self.child[mode][group][0] = [True,True]
        self.checks = {name:dict(passed=True) for name in ("plain","cached","review")}

    def vote(self):
        return assess(self.groups,self.parent,self.parent,self.child,"pairedB",self.checks)

    def test_requires_both_modes_and_exact_composition(self):
        self.assertTrue(self.vote()["local_pass"])
        self.child["cached"]["combine"][0][1] = False
        self.assertIn(["parent","cached","combine","exact","no gain"],self.vote()["failures"])
        self.assertFalse(self.vote()["local_pass"])

    def test_individual_loss_survives_equal_total(self):
        self.child["plain"]["retention"].reverse()
        self.assertFalse(self.vote()["local_pass"])

    def test_independent_replay_and_calibration_vetoes(self):
        for check in self.checks.values():
            check["passed"] = False
            self.assertFalse(self.vote()["local_pass"])
            check["passed"] = True
        self.child["cached"]["calibration"][0] = 2
        self.assertFalse(self.vote()["local_pass"])
