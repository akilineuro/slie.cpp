import unittest

from experiments.growth_score import compare


class Scores(unittest.TestCase):
    def test_offsetting_losses(self):
        def model(outcomes):
            record = {"calibration":[1,2], "group":outcomes}
            return {"plain":record, "cached":record}
        base = model([[True, True], [False,False]])
        changed = model([[True,False], [True,True]])
        result = compare(base, changed, {"group":[1,2]})
        for mode in ("plain","cached"):
            self.assertEqual(result[mode]["group"]["exact"]["gains"], [1])
            self.assertEqual(result[mode]["group"]["exact"]["losses"], [0])
            self.assertEqual(result[mode]["group"]["first"]["losses"], [])
        with self.assertRaises(ValueError):
            compare(base, changed, {"group":[1]})
        with self.assertRaises(ValueError):
            compare(base, model([[True,1],[False,False]]), {"group":[1,2]})
