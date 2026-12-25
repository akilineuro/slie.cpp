import unittest
from importlib.util import find_spec

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("requires numerical extras")

from slie_cpp.instruction_objective import bind, check, metrics, plan, constraints


class Verified(unittest.TestCase):
    def test_binding(self):
        seq = [([1],[3,4]),([2],[3,5])]
        def verify(i,y):
            return tuple(seq[i][1])==y
        frozen,pairs = bind(seq,[(0,1)],verify)
        seq[0][1][1] = 99
        self.assertEqual(frozen[0][1],(3,4))
        self.assertEqual(pairs,((0,1),))
        for fn in (lambda i,y:True,lambda i,y:False,
                   lambda i,y:True if verify(i,y) else None):
            with self.assertRaises(PermissionError):
                bind(seq,[(0,1)],fn)
        for bad in ([(0,0)],[(0,2)],[(0,1),(1,0)],[(False,1)],[]):
            with self.assertRaises(ValueError):
                bind(seq,bad,verify)
        for answers in (([3],[3]),([3,4],[3]),([3],[3,4])):
            with self.assertRaises(ValueError):
                bind([([1],answers[0]),([2],answers[1])],[(0,1)],verify)

    def test_budget_includes_crossed_assignments(self):
        with self.assertRaises(ValueError):
            bind([([1],[2]*65),([2],[3]*65)],[(0,1)],lambda *a:True)

    def test_bias_and_direction(self):
        pref,sens = metrics([[4,2],[2,-2]])
        np.testing.assert_array_equal(pref,[3,0])
        np.testing.assert_array_equal(sens,[1,2])
        self.assertFalse(check([[4,2]],[[6,1]])["passed"])
        self.assertFalse(check([[4,-4]],[[2,-2]])["passed"])
        self.assertFalse(check([[0,0]],[[7,-2]])["passed"])
        self.assertFalse(check([[0,0]],[[1.4999999,-2]])["passed"])
        self.assertTrue(check([[1,1]],[[2,-2]])["passed"])
        for bad in ([],[1,2],[[np.inf,0]],[[0,np.nan]]):
            with self.assertRaises(ValueError):
                metrics(bad)

    def test_permutation(self):
        g = np.array([[3.,2.],[1.,-.5]])
        jac = np.array([[[1.,1.,0.],[1.,-1.,0.]],[[1.,0.,1.],[1.,0.,-1.]]])
        m = np.array([[0.,1.,1.]])
        b = np.array([1.])
        x,_ = plan(m,b,g,jac)
        y,_ = plan(m,b,-g[:,::-1],-jac[:,::-1])
        np.testing.assert_allclose(x,y,atol=1e-6)
        self.assertTrue(check(g,g+jac@x)["passed"])

    def test_impossible_guard(self):
        with self.assertRaises(ArithmeticError):
            plan(np.array([[-1.]]),np.array([1.]),[[0,0]],np.array([[[1.],[-1.]]]))


@unittest.skipUnless(find_spec("mlx"),"requires MLX")
class Graph(unittest.TestCase):
    def test_replay_and_collapsed_feature(self):
        import mlx.core as mx
        from experiments.instruction_control import trial
        with mx.stream(mx.cpu):
            control = trial(.125)
            collapsed = trial(0.)
        self.assertEqual(control["paired"],control["targets"])
        self.assertEqual(control["ordinary"],[5,3,3])
        self.assertTrue(control["report"]["replay"]["accepted"])
        self.assertFalse(collapsed["report"]["accepted"])
        self.assertEqual(collapsed["parent"],collapsed["paired"])

    def test_suffix_can_reverse_direction(self):
        import mlx.core as mx
        from slie_cpp.instruction_objective import measure

        class Toy:
            def logits(self,w,x):
                if len(x)==2:
                    return mx.array([2.,0.,-6.]) if x[0]==0 else mx.array([0.,2.,-6.])
                return mx.array([0.,0.,-4. if x[0]==x[-1] else 4.])

        seq = (((0,),(2,0,2)),((1,),(2,1,2)))
        gaps,_ = measure(Toy(),{},seq,((0,1),))
        np.testing.assert_allclose(gaps[0],[2,-2])
        self.assertTrue(check([[0,0]],gaps[:1])["passed"])
        self.assertFalse(check([[0,0],[0,0]],gaps)["passed"])

    def test_graph_derivatives_for_unequal_answers(self):
        import mlx.core as mx
        from test_factored_rank import decoder
        from slie_cpp.instruction_objective import measure
        seq = (((2,),(5,6,7)),((3,),(5,8,9,7)))
        with mx.stream(mx.cpu):
            for arch in ("qwen2","llama"):
                net = decoder(arch)
                key = next(iter(net.candidates))
                ids = np.arange(net.w[key].size)
                gaps,j = measure(net,{},seq,((0,1),),key=key,ids=ids)
                for i,(x,_) in enumerate(seq):
                    def difference(v):
                        def ll(y):
                            total = mx.array(0.)
                            for k,t in enumerate(y):
                                z = net.logits({key:v},list(x+y[:k]))
                                total = total + (z[t]-mx.logsumexp(z))
                            return total
                        return ll(seq[0][1])-ll(seq[1][1])
                    val,grad = mx.value_and_grad(difference)(net.w[key])
                    self.assertAlmostEqual(val.item(),gaps[1,i],places=5)
                    np.testing.assert_allclose(np.asarray(grad).flatten(),j[1,i],atol=1e-5)

    def test_training_isolation(self):
        from experiments.instruction_trial import cases, training
        rows = cases()
        with self.assertRaises(ValueError):
            training(rows[2:4])
        self.assertTrue(all(k!="training" for k,_,_,_ in rows[2:]))
