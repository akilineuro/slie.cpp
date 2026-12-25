import unittest
from importlib.util import find_spec

from slie_cpp.ffn_credit import interiors


class Credit(unittest.TestCase):
    def test_span(self):
        self.assertEqual(interiors([[1, 2, 3, 4], [1, 7, 4]]), [(1, 3), (1, 2)])
        for rows in ([], [[1]], [[1], [1]], [[1,2], [1,3]], [[2,3], [4,3]],
                     [[1,2,3], [1,3]]):
            with self.assertRaises(ValueError):
                interiors(rows)

    @unittest.skipUnless(find_spec("mlx"), "optional MLX backend")
    def test_mask(self):
        import mlx.core as mx
        from slie_cpp.graph import Operation, Graph
        from slie_cpp.internal_debug import Decoder
        net = Decoder.__new__(Decoder)
        net.analysis = False
        net.graph = Graph("qwen2", (
            Operation("e", "embedding", (), ("emb",), 2),
            Operation("y", "linear", ("e",), ("w",), 2, "ffn"),
        ))
        net.families = net.graph.candidates
        net.w = {"emb":mx.array([[1.,2.],[3.,4.],[5.,6.]]), "w":mx.eye(2)}
        ids = [0,1,2]
        def apply(w, span):
            return net.logits({"w":w}, ids, ffn_gradient_span=span)
        w = net.w["w"]
        self.assertTrue(mx.array_equal(apply(w, None), apply(w, (1,2))).item())
        g = mx.grad(lambda v: mx.sum(apply(v, (1,2))))(w)
        self.assertEqual(g.tolist(), [[3.,4.],[3.,4.]])
        for span in ((0,3), (-1,1), (1,1), (True,2)):
            with self.assertRaises(ValueError):
                apply(w, span)
