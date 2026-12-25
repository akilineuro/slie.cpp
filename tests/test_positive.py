import unittest

from experiments.audit_positive import summarize
from experiments.operator_positive import NEW, TESTS, plan


class PositiveTrial(unittest.TestCase):
    def setUp(self):
        self.data = {label:{c.name:c.target for c in TESTS} for label in ("base","signed","positive")}

    def test_preservation_and_gain(self):
        self.assertEqual(len(plan()["cases"]),234)
        a,b = NEW["methods"]["held_out"][:2]
        self.data["signed"][a.name] = " |"
        self.data["base"][b.name] = " |"
        out = summarize(self.data)["fresh_held_out"]
        self.assertEqual(out["positive"]["wins"],[b.name])
        self.assertEqual(out["positive"]["losses"],[])
        self.assertEqual(out["signed"]["losses"],[a.name])
        self.data["positive"][a.name] = " |"
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_incomplete_or_unrelated_prediction(self):
        c = NEW["methods"]["retention"][0]
        self.data["positive"][c.name] = "unrelated"
        with self.assertRaises(ValueError):
            summarize(self.data)
        del self.data["positive"][c.name]
        with self.assertRaises(ValueError):
            summarize(self.data)
