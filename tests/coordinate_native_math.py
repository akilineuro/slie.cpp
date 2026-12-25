import unittest
import numpy as np

from experiments.coordinate_native import partition
from experiments.coordinate_native_report import transitions
from slie_cpp.repair_feasibility import bounded_preview, minimum_radius


class NativeProposal(unittest.TestCase):
    def test_guard_neutral_after_fp32_with_or_without_clipping(self):
        a = np.array([[1,1,0],[0,1,1]],float)
        g = np.array([[1,0,-1]],float)
        s = np.array([.25,.5,1.])
        for cap in (.3,10.):
            delta,report = bounded_preview(a,[1,1],g,s,cap)
            self.assertLessEqual(np.linalg.norm(delta/s),cap)
            self.assertEqual(report["fraction"]<1,cap==.3)
            self.assertAlmostEqual(report["radius"],minimum_radius(a,[1,1],g,[0],s)["radius"])
            self.assertTrue(np.all(a@delta>=report["fraction"]-1e-6))
            np.testing.assert_allclose(g@delta,0,atol=1e-6)
            np.testing.assert_array_equal(delta,delta.astype("f"))

    def test_no_fallback_for_impossible_or_bad_request(self):
        for cap in (0,True,float("inf")):
            with self.assertRaises(ValueError):
                bounded_preview([[1]],[1],[[1]],[1],cap)
        with self.assertRaises(ArithmeticError):
            bounded_preview([[1]],[1],[[1]],[1],2.)

    def test_answer_ending_and_net_zero_loss(self):
        correct = [(1,1,.1),(2,2,.1)]
        wrong = [(1,1,.1),(2,3,.9)]
        result = transitions([correct,wrong],[wrong,correct])
        self.assertEqual((result["correct"],result["opening"],result["lost"],result["gained"]),
                         (1,2,1,1))

    def test_rewordings_and_prefixed_repairs_cannot_enter_planning(self):
        rows = [dict(mode="plain",group="direct")]*2+[dict(mode="plain",group="planning")]*6
        rows += [dict(mode="header",group="direct"),dict(mode="plain",group="transfer")]
        seq = [([i],[10]) for i in range(10)]
        self.assertEqual(partition(rows,seq),seq[:8])
        for x in ([1],[2,10]):
            with self.assertRaises(ValueError):
                partition(rows,seq[:-1]+[(x,[1])])

    def test_stop_at_first_divergence_without_claiming_later_tokens(self):
        from experiments.coordinate_native_report import first_change
        table = {3:(False,b" "),4:(False,b"1")}
        self.assertEqual(first_change([(1,3,.4),(2,4,.5)],table),
                         dict(position=0,kind="space",piece_hex="20"))
        self.assertEqual(first_change([(1,1,.1),(2,4,.3)],table)["kind"],"digit")
        self.assertIsNone(first_change([(1,1,.1)],table))
