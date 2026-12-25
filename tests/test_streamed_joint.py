from importlib.util import find_spec
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("numerical extras required")

from slie_cpp.planner import restore_joint
from slie_cpp.streamed_joint import StreamedJacobian


class Streamed(unittest.TestCase):
    def compare(self, delta, matrix, parent, trial, mask, scale=None, capacity=2):
        rows = np.asarray(matrix, dtype=float)
        plan = None if scale is None else SimpleNamespace(scale=np.asarray(scale))
        ref = restore_joint(delta, rows, parent, trial, mask, plan)
        budget = capacity*len(delta)*8
        source = StreamedJacobian(len(rows), len(delta), rows.__getitem__, budget)
        result = restore_joint(delta, source, parent, trial, mask, plan)
        self.assertLessEqual(source.stats()["row_bytes"],budget)
        self.assertEqual(ref is None, result is None)
        if ref is not None:
            np.testing.assert_allclose(result[0], ref[0], rtol=1e-6,atol=1e-7)
            self.assertLessEqual(result[1]["norm_ratio"],1)
            self.assertGreater(result[1]["predicted_min_repair"],0)
            self.assertGreaterEqual(result[1]["predicted_min_clearance"],0)
        return result

    def test_weighted_radius_and_equalities(self):
        rows = [[0,1,0],[0,0,1],[1,1,0],[2,2,0],[0,0,0]]
        for cap in (2,3,4):
            out = self.compare([1,1,0],rows,[-.1,1],[.5,.9],[True,False],[.5,2,1],cap)
            self.assertIsNotNone(out)
            np.testing.assert_allclose(np.array(rows[2:]) @ (out[0]-[1,1,0]),0,atol=3e-7)

    def test_infeasible_and_flat(self):
        for row in ([0,0],[0,1]):
            self.assertIsNone(self.compare([1,0],[[1,0],row,[1,0]],[-.1,1],[.5,.99],[True,False]))

    def test_random_systems(self):
        rng = np.random.default_rng(4123)
        passed = 0
        for k in range(48):
            rows = rng.normal(size=(9,24))
            out = self.compare(rng.normal(size=24),rows,[-1]*4+[1]*4,
                               [.6]*4+[.97 if k%2 else -15]*4,
                               [True]*4+[False]*4,rng.uniform(.5,2,24),2+k%5)
            passed += int(out is not None)
        self.assertGreater(passed,0)
        self.assertLess(passed,48)

    def test_changed_recomputation(self):
        rng = np.random.default_rng(3)
        source = StreamedJacobian(3,4,lambda i:rng.normal(size=4),64)
        with self.assertRaisesRegex(ValueError,"changed derivative"):
            source.prepare(np.ones(4),np.ones(4))

    def test_budget_and_malformed(self):
        with self.assertRaises(MemoryError):
            StreamedJacobian(3,4,lambda i:np.ones(4),63)
        for row in (np.ones(3),np.full(4,np.nan)):
            with self.assertRaises(ValueError):
                StreamedJacobian(3,4,lambda i:row,64).prepare(np.ones(4),np.ones(4))

    @unittest.skipUnless(find_spec("mlx"),"requires MLX")
    def test_hook_remeasures_every_gain_and_guard(self):
        import mlx.core as mx
        from slie_cpp.earned_step import mlx_protection

        class Decoder:
            def __init__(self,curvature):
                self.curvature = curvature

            def logits(self,w,x):
                a,b = w["v"]
                z = (2 + b - self.curvature*a*(b+.1)**2) if x[0]==0 else a - .25
                return mx.stack([z,mx.array(0.)])

        for curvature in (0,2):
            results = []
            for budget in (64,32):
                audit = []
                hook = mlx_protection(Decoder(curvature),lambda w:w,
                    [([0],[0]),([1],[0]),([2],[0])],
                    [("earned",),("repair",),("repair",)],audit,max_bytes=budget)
                parent = {"v":mx.array([0.,0.])}
                out = hook(parent,{"v":mx.array([1.,-.1])},[])
                details = audit[0]["restoration"]
                self.assertEqual(details["accepted"],curvature==0)
                self.assertEqual(len(details["checked"]),3)
                if budget == 32:
                    self.assertEqual(details["streamed"]["row_bytes"],32)
                    self.assertEqual(details["streamed"]["rows"],3)
                results.append(out["v"].tolist())
            self.assertEqual(*results)

    @unittest.skipUnless(find_spec("mlx"),"requires MLX")
    def test_already_solved_probe(self):
        from experiments.streamed_joint_probe import first_repair
        self.assertIsNone(first_repair([("earned",)*4]*6))
        self.assertEqual(first_repair([("earned",),("earned","repair")]),(1,1))
