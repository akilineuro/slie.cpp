import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("requires NumPy")

from slie_cpp.instruction_selection import Movement, RadiusExceeded, coordinate_scale


class MovementTests(unittest.TestCase):
    def test_stored_rounding(self):
        eps = float(np.finfo(np.float32).eps)
        parent = np.ones(1, np.float32)
        move = Movement([1], .9*eps, parent)
        with self.assertRaises(RadiusExceeded) as exc:
            move.check(np.array([.75*eps], np.float32))
        self.assertEqual(exc.exception.phase, "stored")
        self.assertEqual(parent.item(), 1.)
        self.assertFalse(move.history)

    def test_bounds(self):
        move = Movement([.5], 2., np.zeros(1, np.float32))
        move.check(np.ones(1, np.float32))
        self.assertEqual(move.history[0]["stored"], 2.)
        with self.assertRaises(RadiusExceeded) as exc:
            move.preflight(np.zeros((1,2)), np.array([[[1.],[-1.]]]), 1.5)
        self.assertEqual(exc.exception.phase, "sensitivity_floor")
        with self.assertRaises(RadiusExceeded) as exc:
            move.check(np.array([1.01], np.float32))
        self.assertEqual(exc.exception.phase, "proposal")
        with self.assertRaises(ArithmeticError):
            move.preflight(np.zeros((1,2)), np.ones((1,2,1)), 1.5)

    def test_invalid_inputs(self):
        for scale, radius in ((0., 1.), (1., np.nan), (1., -1.), (np.inf, 1.)):
            with self.assertRaises(ValueError):
                Movement([scale], radius, np.ones(1, np.float32))


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mlx.core as mx
        except ImportError:
            raise unittest.SkipTest("requires MLX")
        mx.set_default_device(mx.cpu)

    def test_profile(self):
        from experiments.instruction_selection_control import profile, IDENTITY
        p = profile((1.,20.,1.))
        s = coordinate_scale(p, IDENTITY, "output", (6,3))
        self.assertLess(s[1], s[0])
        for digest, shape in (("2"*64,(6,3)), (IDENTITY,(3,6))):
            with self.assertRaises(ValueError):
                coordinate_scale(p, digest, "output", shape)

    def test_selection_tradeoff(self):
        from experiments.instruction_selection_control import run, RISK
        for signal, count, expected in ((.25,5,[False,True]), (1.,4,[True,False]),
                                        (0.,6,[False,False])):
            reports = [run(signal,RISK["uniform"],count,8.,rule)
                       for rule in ("target","paired")]
            self.assertEqual([r["accepted"] for r in reports], expected)
            self.assertEqual(reports[0]["coordinates"], reports[1]["coordinates"])
