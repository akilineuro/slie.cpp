"""A zero-update storage gain cannot earn learning credit."""
import unittest
from experiments.path_shared_audit import assess


class Trial(unittest.TestCase):
    def setUp(self):
        self.groups = {"study":[1,2],"retention":[1,2]}

    @staticmethod
    def scores(first,second):
        return {mode:dict(study=[[first,first],[second,second]],
                          retention=[[True,True],[False,False]],calibration=[1])
                for mode in ("plain","cached")}

    def test_split_gains_cannot_substitute_for_one_new_success(self):
        result = assess(self.groups,self.scores(True,False),self.scores(False,True),self.scores(True,True))
        self.assertFalse(result["passed"])
        self.assertEqual(result["credit"]["cached"]["study"],[])

    def test_new_credit_and_conversion_loss_are_separate(self):
        base = self.scores(False,False)
        control = self.scores(False,True)
        candidate = self.scores(True,True)
        self.assertTrue(assess(self.groups,base,control,candidate)["passed"])
        candidate["cached"]["study"][1] = [True,False]
        result = assess(self.groups,base,control,candidate)
        self.assertFalse(result["passed"])
        self.assertIn(["control","cached","study","exact","lost"],result["failures"])

    def test_saturated_group_stays_closed(self):
        full = self.scores(True,True)
        result = assess(self.groups,full,full,full)
        self.assertFalse(result["passed"])
        self.assertIn(["original","plain","study","exact","saturated"],result["failures"])
