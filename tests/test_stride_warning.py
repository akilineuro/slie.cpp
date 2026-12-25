import unittest

from slie_cpp.margin_warning import evaluate, predict, WarningPanel


class WarningTests(unittest.TestCase):
    def test_boundary_first_and_matched_control(self):
        panel = {5:[(20,20),(20,19),(10,1)],4:[(2,2)],2:[(2,2)],1:[(6,5)]}
        self.assertEqual(predict(panel,50),WarningPanel((1,5),(2,4),((1,0),(5,1))))
        self.assertEqual(predict({3:[(20,19)]},51),WarningPanel((),(),()))

    def test_checks_tail_after_warning(self):
        for v in (None,True,-1,float("inf"),float("nan"),1e40):
            with self.assertRaises(ValueError):
                predict({0:[(20,19),(2,v)]},50)

    def test_bad_input(self):
        for data in ({},{True:[(1,2)]},{3:[]},{1:[(2,)]},{-1:[(1,2)]}):
            with self.assertRaises(ValueError):
                predict(data,50)
        for strength in (0,True,0.05,1000):
            with self.assertRaises(ValueError):
                predict({0:[(1,2)]},strength)

    def test_outcomes(self):
        self.assertEqual(evaluate([0,1,2,3],[1,2],[0,2]),
                         dict(hits=[2],misses=[0],false_alarms=[1],correct_negatives=1))
        self.assertEqual(evaluate([0],[],[])["correct_negatives"],1)
        for args in (([],[],[]),([0],[1],[]),([0],[],[1]),([0],[0,0],[]),([0],[],[False])):
            with self.assertRaises(ValueError):
                evaluate(*args)
