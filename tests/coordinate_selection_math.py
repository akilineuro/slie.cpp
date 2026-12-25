import unittest
from unittest.mock import patch
import numpy as np

from experiments.coordinate_benchmark import trial
from slie_cpp.coordinate_selection import select_coordinates
from slie_cpp.repair_feasibility import minimum_radius


class Selection(unittest.TestCase):
    def setUp(self):
        self.args = ([[2,2,1],[1,1,-1]],[1,1],[[1,1,1]],[0],[1]*3,[0]*3,[0,1])

    def test_zero_mean_coordinate_recovers_joint_direction(self):
        ids,report = select_coordinates(*self.args)
        self.assertIn(2,ids)
        self.assertEqual(len(ids),2)
        self.assertTrue(report["changed"])
        self.assertEqual(report["baseline"]["status"],"blocked_direction")
        self.assertAlmostEqual(report["selected"]["radius"],np.sqrt(2))

    def test_no_change_if_equal_or_unresolved(self):
        for status in (dict(status="feasible",radius=1.),dict(status="unresolved")):
            with patch("slie_cpp.coordinate_selection.minimum_radius",
                       side_effect=[status,dict(status="feasible",radius=1.)]):
                ids,report = select_coordinates(*self.args)
                self.assertFalse(report["changed"])
                self.assertEqual(ids.tolist(),[0,1])

    def test_protect_budget_and_validate_pool(self):
        for blocks,base in (([0,0,1],[0,1]),([0,0,0],[1,1]),([0]*3,[0,3]),
                            ([0,0],[0,1]),([0]*3,[True,False])):
            with self.assertRaises(ValueError):
                select_coordinates(*self.args[:5],blocks,base)
        ids,_ = select_coordinates(*self.args[:5],[4,4,8],[0,2])
        self.assertEqual(len(ids),2)
        self.assertIn(2,ids)

    def test_direct_solve_nearly_opposed_and_parallel(self):
        g = np.empty((0,2))
        report = minimum_radius([[1,0],[-1,.001]],[1,1],g,[],[1,1])
        self.assertAlmostEqual(report["radius"],np.hypot(1,2000),places=6)
        aligned = minimum_radius([[1,0],[2,0]],[1,4],g,[],[1,1])
        self.assertAlmostEqual(aligned["radius"],2)
        blocked = minimum_radius([[1,0],[-1,0]],[1,1],g,[],[1,1])
        self.assertEqual(blocked["status"],"unresolved")

    def test_oracle_agreement_and_determinism(self):
        for seed in (0,7,13,41):
            result = trial(seed)
            self.assertEqual(result,trial(seed))
            self.assertLessEqual(result["after"],result["before"]+1e-8)
            self.assertGreaterEqual(result["after"],result["best"]-1e-8)
