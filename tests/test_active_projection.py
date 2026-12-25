import unittest
from importlib.util import find_spec

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("requires numerical extras")

from slie_cpp.active_projection import minimum_step
from slie_cpp.halfspaces import project_rows


class Projection(unittest.TestCase):
    def test_known_active_solution(self):
        rng = np.random.default_rng(177)
        for _ in range(48):
            a = rng.normal(size=(10,20))
            expected = a[:5].T @ rng.uniform(.01,1,5)
            b = a @ expected
            b[5:] -= rng.uniform(.01,.5,5)
            result,_ = minimum_step(a,b)
            np.testing.assert_allclose(result,expected,rtol=1e-7,atol=1e-8)
            dense,_ = project_rows(np.zeros(20),a,b)
            np.testing.assert_allclose(result,dense,rtol=1e-7,atol=1e-8)

    def test_inconsistent_active_set_can_release_constraint(self):
        a = [[1.,1.],[1.,0.],[0.,1.]]
        # The diagonal enters first, then becomes slack.
        result,_ = minimum_step(a,[1.6,1.,1.])
        np.testing.assert_allclose(result,[1.,1.])

    def test_redundancy_infeasibility_and_invalid(self):
        x,_ = minimum_step([[1.],[2.],[0.]],[1.,2.,0.])
        self.assertEqual(x.tolist(),[1.])
        for a,b in (([[1.],[-1.]],[1.,1.]),([[0.]],[1.])):
            with self.assertRaises(ArithmeticError):
                minimum_step(a,b)
        for a,b in (([],[]),([[1.]],[np.nan]),([[1.,2.]],[1.,2.])):
            with self.assertRaises(ValueError):
                minimum_step(a,b)

    @unittest.skipUnless(find_spec("mlx"),"requires MLX")
    def test_weak_signal(self):
        import mlx.core as mx
        from experiments.instruction_control import trial
        with mx.stream(mx.cpu):
            control = trial(.015)
        self.assertEqual(control["report"]["solve"]["solver"],"active")
        self.assertEqual(control["paired"],control["targets"])
        self.assertTrue(control["report"]["contrast"]["passed"])
