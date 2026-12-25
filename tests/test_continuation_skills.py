import unittest

from experiments.continuation_skills_audit import review


class SequentialReview(unittest.TestCase):
    def setUp(self):
        self.panels = {k:[None] for k in ("retention","A","A_new","A_wording","B","B_new","B_wording")}

    def results(self, correct):
        return {m:dict({k:[[k in correct,k in correct,""]] for k in self.panels},
                       calibration=[11,12]) for m in ("plain","cached")}

    def test_no_lost_parent_or_original_pass(self):
        original = self.results({"retention"})
        parent = self.results({"retention","A","A_new","A_wording"})
        candidate = self.results(set(self.panels))
        def check():
            return review(self.panels,original,parent,candidate,"B")
        self.assertTrue(check()["local_pass"])
        candidate["cached"]["A_new"][0][1] = False
        self.assertIn(["parent","cached","A_new","exact","lost"],check()["failures"])
        candidate["cached"]["A_new"][0][1] = True
        candidate["plain"]["retention"][0][1] = False
        self.assertIn(["original","plain","retention","exact","lost"],check()["failures"])

    def test_missing_transfer_and_changed_calibration(self):
        original = self.results({"retention"})
        child = self.results({"retention","A","A_new"})
        child["cached"]["calibration"][0] += 1
        result = review(self.panels,original,original,child,"A")
        self.assertFalse(result["local_pass"])
        self.assertIn(["original","plain","A_wording","exact","no gain"],result["failures"])
        self.assertIn(["original","cached","calibration","drift"],result["failures"])
