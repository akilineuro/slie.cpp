"""Numerical checks for one bounded correction in the selected coordinates."""
import unittest
import numpy as np

from slie_cpp.planner import UpdatePlan
from slie_cpp.window_correction import correct


class BoundedCorrection(unittest.TestCase):
    def setUp(self):
        self.plan = object.__new__(UpdatePlan)
        self.plan.scale = np.array([1., .5, .25])
        self.delta = np.array([1., 0., 0.])

    def test_positive_gaps_stay_in_ball_after_fp32(self):
        matrix = [[0,1,0],[0,0,1]]
        for rhs in ([.01,.02],[10,20]):
            out, info = correct(self.plan,self.delta,matrix,rhs)
            self.assertLessEqual(info["movement"], .25)
            self.assertLessEqual(info["radius_ratio"],1.)
            self.assertTrue(all(v>0 for v in info["predicted"]))
            np.testing.assert_array_equal(out,out.astype("f"))
            np.testing.assert_array_equal(self.delta, [1,0,0])

    def test_opposing_or_outward_changes_are_rejected(self):
        for matrix, rhs in (([[0,1,0],[0,-1,0]],[.2,.2]), ([[1,0,0]],[.1]),
                            ([[0,1,0]],[float("nan")]), ([[0,1,0]],[-1])):
            with self.assertRaises(ValueError):
                correct(self.plan,self.delta,matrix,rhs)

    def test_locked_component_survives_radius_clip_and_dependent_guards(self):
        guards = [[1,1,0],[2,2,0]]
        out,info = correct(self.plan,self.delta,[[0,1,1]],[4],protected=guards)
        self.assertEqual(info["rank"],1)
        self.assertLessEqual(info["guard_drift"],1e-6)
        np.testing.assert_allclose(guards@(out-self.delta),0,atol=1e-6)
        self.assertGreater(out[1]+out[2],0)
        self.assertLessEqual(info["movement"],.25)
        self.assertLessEqual(info["radius_ratio"],1.)

    def test_reject_crossed_or_invalid_guards(self):
        for rows in ([[0,1,0]],[[1,0,0]],[[0,0,0]],[[1,2]],[[0,0,float("nan")]],
                     [[1,1,0]]*32,[]):
            with self.assertRaises(ValueError):
                correct(self.plan,self.delta,[[0,1,0]],[1],protected=rows)
