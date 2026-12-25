import unittest
from types import SimpleNamespace

from slie_cpp.ffn_credit import crossed_spans
from slie_cpp.graph import Operation, Graph

try:
    import numpy as np
except ImportError:
    np = None


class Spans(unittest.TestCase):
    def test_orders(self):
        for early in (True, False):
            def prompt(op, x):
                return [0, op, 9, x, 0] if early else [0, x, 9, op, 0]
            grid = [[prompt(op,x) for x in (4,5)] for op in (2,3)]
            expected = {"instruction":(1,2), "operand":(3,4)}
            if not early:
                expected = {"instruction":(3,4), "operand":(1,2)}
            self.assertEqual(crossed_spans(grid), expected)

    def test_misaligned_rows(self):
        for bad in ([0,3,5], [0,3,6,0], [0,2,5,0], [0,True,5,0]):
            with self.assertRaises(ValueError):
                crossed_spans([[[0,2,4,0],[0,2,5,0]], [[0,3,4,0],bad]])
        with self.assertRaises(ValueError):
            crossed_spans([[[0,2,4,0],[0,2,5,0]]]*2)


@unittest.skipIf(np is None, "requires NumPy")
class Signals(unittest.TestCase):
    def test_down_slices(self):
        from slie_cpp.credit_geometry import down_signals
        graph = Graph("fixture", (
            Operation("features","swiglu",(),(),6),
            Operation("out","linear",("features",),("weight",),2,"ffn"),
        ))
        x = np.arange(24).reshape(4,6)
        dy = np.arange(8).reshape(4,2)
        result = down_signals(SimpleNamespace(graph=graph), {"weight":(x,dy)},
                              {"instruction":(1,2), "operand":(2,3)}, 2)
        for key, rows in (("instruction",[1]),("operand",[2]),("joint",[1,2]),("full",range(4))):
            dense = dy[list(rows)].T @ x[list(rows)]
            np.testing.assert_equal(result[key],dense[:,[0,3]].T.ravel())

    def test_physical_interference(self):
        from slie_cpp.credit_geometry import held_out_response
        signs = np.array([1,-1,-1,1]*3)
        credit = signs[:,None] * np.array([[1,0]])
        full = credit + np.array([[2,0]])
        focus, actual = held_out_response(credit,full,signs)
        self.assertTrue((focus>0).all())
        self.assertEqual(int((actual>0).sum()), 6)
        # A held-out block cannot change its own direction or physical scores.
        other = credit.copy()
        other[:4] = signs[:4,None] * np.array([[0,1]])
        _, changed = held_out_response(other,full,signs)
        np.testing.assert_array_equal(actual[0],changed[0])

    def test_refuse_degenerate_contrasts(self):
        from slie_cpp.credit_geometry import held_out_response
        signs = np.array([1,-1,-1,1]*2)
        g = np.ones((8,2))
        with self.assertRaises(ArithmeticError):
            held_out_response(g,g,signs)
        for bad in (signs[:-1], np.ones_like(signs), -2*signs):
            with self.assertRaises(ValueError):
                held_out_response(g,g,bad)

    def test_screen_uses_physical_response(self):
        from slie_cpp.credit_screen import screen_responses
        good = np.full((2,4), 0.1)
        bad = good.copy()
        bad[1,3] = 0.0
        sizes = {"a":2,"b":2}
        evidence = {"a":(good,good), "b":(bad,good)}
        self.assertTrue(screen_responses(evidence,sizes)["eligible"])
        evidence["b"] = good,bad
        result = screen_responses(evidence,sizes)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["groups"]["b"]["masked_only"], 1)
        self.assertEqual(result["groups"]["b"]["both_improve"], 3)
        for wrong in (good[:1], good > 0, good * np.nan, good * 11):
            with self.assertRaises(ValueError):
                screen_responses({"a":(good, good), "b":(good, wrong)}, sizes)
        with self.assertRaises(ValueError):
            screen_responses({"a": (good,good)}, sizes)
