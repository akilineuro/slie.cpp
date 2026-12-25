from importlib.util import find_spec
import unittest

from slie_cpp.replay_roles import roles, trace_roles


class Roles(unittest.TestCase):
    def test_wrong_prefix(self):
        self.assertEqual(roles([True, False, True, False]),
                         ("earned", "repair", "conditional", "repair"))
        self.assertEqual(roles([False, True]), ("repair", "conditional"))
        self.assertEqual(roles([True, True]), ("earned", "earned"))

    def test_invalid_trace(self):
        for flags in ([], [True, 1], [None]):
            with self.assertRaises(ValueError):
                roles(flags)
        for trace in ([], [[]], [[(2,2,0.)]]):
            with self.assertRaises(ValueError):
                trace_roles([([3],[1])],trace)


@unittest.skipUnless(find_spec("numpy"), "requires numerical extras")
class EarnedStep(unittest.TestCase):
    def test_cumulative(self):
        from experiments.earned_control import compare
        cases = compare()
        self.assertEqual(cases["ordinary"][-1]["roles"].count("earned"), 1)
        self.assertEqual(cases["all"][-1]["roles"].count("earned"), 1)
        self.assertEqual([r["roles"].count("earned") for r in cases["earned"]],[2,4,4])
        self.assertEqual([r["audit"]["threatened"] for r in cases["earned"]],[[0],[1],[3]])

    def test_cast_can_flip_winner(self):
        from experiments.earned_control import rounding
        case = rounding()
        self.assertLess(case["audit"]["projection"][0]["residual"],1e-10)
        self.assertFalse(case["audit"]["accepted"])
        self.assertEqual(case["stored"],[1,1])

    def test_missing_native_success_fails_before_gradient(self):
        from slie_cpp.earned_step import guarded_step
        with self.assertRaises(PermissionError):
            guarded_step([-1,2],[3,4],(2,),lambda x:(x,[1,1]),None,required=(1,))

    def test_unresolved_positions_free_to_improve(self):
        from slie_cpp.earned_step import guarded_step
        out,info = guarded_step([-1,1],[1,2],(2,),lambda x:(x,[1,1]),None)
        self.assertEqual(out.tolist(),[1,2])
        self.assertEqual(info["roles"],("repair","conditional"))

    def test_ties_and_new_rival(self):
        from slie_cpp.earned_step import guarded_step
        calls = []
        def grad(i,rival):
            calls.append((i,rival))
            return [-1.]
        def measure(x):
            return ([min(.75,1-x[0])],[2 if x[0] > .25 else 1])
        out,report = guarded_step([0],[1],(1,),measure,grad)
        self.assertTrue(report["accepted"])
        self.assertEqual(calls,[(0,2)])
        self.assertEqual(out.tolist(),[0.])

    def test_later_block_can_break_earlier_guard(self):
        from slie_cpp.earned_step import guarded_step
        def measure(x):
            return ([.1+x[0],.1-x[0]+x[1]],[1,2])
        def grad(i,r):
            return [[1,0],[-1,1]][i]
        out,report = guarded_step([0,0],[-1,-2],(1,1),measure,grad,max_bytes=16)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["lost"],[0])
        self.assertEqual(out.tolist(),[0,0])
        with self.assertRaises(MemoryError):
            guarded_step([0,0],[-1,-2],(1,1),measure,grad,max_bytes=15)

    def test_bad_measurement(self):
        from slie_cpp.earned_step import guarded_step
        for data in (([float('nan')],[0]), ([1],[]), ([1],[-1]), ([1,1],[0,0])):
            with self.assertRaises(ValueError):
                guarded_step([0],[1],(1,),lambda x:data,None)


@unittest.skipUnless(find_spec("mlx") and find_spec("numpy"), "requires MLX")
class Hook(unittest.TestCase):
    def test_entire_bank_across_calls(self):
        import mlx.core as mx
        from slie_cpp.earned_step import mlx_protection

        class Decoder:
            def logits(self,w,x):
                return mx.stack([w["v"][x[0]],mx.array(0.)])

        audit = []
        hook = mlx_protection(Decoder(), lambda w:w, [([0],[0]),([1],[0])],
                              [("earned",),("repair",)],audit)
        p = {"v":mx.array([1.,-1.])}
        q = hook(p,{"v":mx.array([-1.,2.])},[])
        self.assertEqual(q["v"].tolist(),[1.,2.])
        r = hook(q,{"v":mx.array([2.,-1.])},[])
        self.assertEqual(r["v"].tolist(),[2.,2.])
        self.assertEqual([a["threatened"] for a in audit],[[0],[1]])

    def test_losing_confidence_without_changing_a_winner(self):
        import mlx.core as mx
        from slie_cpp.earned_step import mlx_protection

        class Decoder:
            def logits(self,w,x):
                return mx.stack([w["v"][x[0]],mx.array(0.)])

        history = []
        hook = mlx_protection(Decoder(), lambda w:w, [([0],[0]),([1],[0])],
                              [("earned",),("earned",)],history)
        parent = {"v":mx.array([4.,4.])}
        step = {"v":mx.array([3.875,4.25])}
        self.assertIs(hook(parent, step, []), parent)
        self.assertEqual(history[0]["lost"], [])
        self.assertFalse(history[0]["accepted"])
        left, right = history[0]["confidence"]
        self.assertTrue(right["passed"])
        self.assertFalse(left["passed"])
        self.assertLess(left["mean_nll_increase"], .02)
        self.assertGreater(left["extra_shortfall"], 0)

    def test_conditional_success_not_a_guard(self):
        from slie_cpp.earned_step import confidence_votes
        votes = confidence_votes([3],["earned","repair","conditional"],[1,2,3],
                                 [4,-2,5],[4,2,-1],[1,2,0])
        self.assertEqual(len(votes),1)
        self.assertEqual(votes[0]["count"],1)
        self.assertTrue(votes[0]["passed"])
        with self.assertRaises(ValueError):
            confidence_votes([2],["repair","earned"],[1,2],[-2,5],[2,-1],[1,0])

    def test_recheck_after_projection(self):
        import mlx.core as mx
        from slie_cpp.earned_step import mlx_protection

        class Decoder:
            def logits(self,w,x):
                v = w["v"]
                return mx.stack([v[0] if x[0] == 0 else v[1]-v[0],mx.array(0.)])

        history = []
        hook = mlx_protection(Decoder(), lambda w:w, [([0],[0]),([1],[0])],
                              [("earned",),("earned",)],history)
        parent = {"v":mx.array([1.,3.])}
        # Restoring the first coordinate leaves the second answer correct
        # but reduces its margin from 2 to 1.
        self.assertIs(hook(parent, {"v":mx.array([-1.,2.])}, []), parent)
        self.assertEqual(history[0]["threatened"],[0])
        self.assertEqual(history[0]["lost"],[])
        self.assertFalse(history[0]["confidence"][1]["passed"])

    def test_restore_confidence_keeps_repaired_response(self):
        import mlx.core as mx
        from slie_cpp.earned_step import mlx_protection

        class Decoder:
            def logits(self,w,x):
                a,b = w["v"]
                lead = 2 + b if x[0] == 0 else a - .25
                return mx.stack([lead,mx.array(0.)])

        parent = {"v":mx.array([0.,0.])}
        proposed = {"v":mx.array([1.,-.1])}
        for budget in (16,32):
            history = []
            hook = mlx_protection(Decoder(), lambda w:w, [([0],[0]),([1],[0])],
                                  [("earned",),("repair",)],history,max_bytes=budget)
            out = hook(parent, proposed, [])
            report = history[0]
            self.assertFalse(report["confidence"][0]["passed"])
            correction = report["restoration"]
            if budget == 16:
                self.assertEqual(correction["reason"], "gradient_budget")
                self.assertIs(out, parent)
            else:
                self.assertTrue(correction["accepted"])
                self.assertTrue(correction["confidence"][0]["passed"])
                self.assertTrue(report["accepted"])
                self.assertGreater(out["v"][0].item(),.25)
                self.assertGreaterEqual(out["v"][1].item(),0.)

    def test_restore_nonlinear_failure_returns_parent(self):
        import mlx.core as mx
        from slie_cpp.earned_step import mlx_protection

        class Decoder:
            def logits(self,w,x):
                a,b = w["v"]
                lead = (2 + b - 2*a*(b+.1)**2) if x[0] == 0 else a - .25
                return mx.stack([lead,mx.array(0.)])

        history = []
        hook = mlx_protection(Decoder(),lambda w:w,[([0],[0]),([1],[0])],
                              [("earned",),("repair",)],history)
        parent = {"v":mx.array([0.,0.])}
        out = hook(parent,{"v":mx.array([1.,-.1])},[])
        self.assertIs(out,parent)
        self.assertEqual(history[0]["restoration"]["reason"],"remeasurement")
        self.assertFalse(history[0]["accepted"])
