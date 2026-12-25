import unittest
import numpy as np
from slie_cpp.repair_feasibility import minimum_radius
from experiments.coordinate_control import compare


class RepairGeometry(unittest.TestCase):
    def test_coherent_selector_omits_zero_mean_direction(self):
        repairs = np.array([[2.,2.,1.],[1.,1.,-1.]])
        chosen,left,right = compare(repairs,np.ones((1,3)))
        self.assertTrue(chosen["chosen"])
        self.assertEqual(chosen["status"],"blocked_direction")
        for result in (left,right):
            self.assertEqual(result["status"],"feasible")
            self.assertAlmostEqual(result["radius"],np.sqrt(2))
        good = compare(repairs,np.array([[1.,0.,0.]]))[0]
        self.assertTrue(good["chosen"])
        self.assertAlmostEqual(good["radius"],1.)

    def test_dependent_guards_with_nonzero_changes(self):
        g = [[1,0,0],[2,0,0]]
        a = [[1,1,0],[0,0,1]]
        report = minimum_radius(a,[3,1],g,[1,2],[1,.5,.25])
        self.assertEqual(report["rank"],1)
        self.assertAlmostEqual(report["radius"],np.sqrt(33))
        self.assertEqual(minimum_radius(a,[3,1],g,[1,3],[1,.5,.25])["status"],
                         "inconsistent_guards")

    def test_no_guards_and_slack(self):
        result = minimum_radius([[1,0],[1,1]],[1,-2],np.empty((0,2)),[],[1,1])
        self.assertAlmostEqual(result["radius"],1)

    def test_bad_inputs(self):
        for scale in ([1,0],[1,float("nan")],[1]):
            with self.assertRaises(ValueError):
                minimum_radius([[1,0]],[1],[[0,1]],[0],scale)
