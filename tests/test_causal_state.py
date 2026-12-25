import unittest

from slie_cpp.causal_state import initialize, plan, scan
from slie_cpp.graph import dense_graph
from test_graph import shapes

try:
    import mlx.core as mx
except ImportError:
    mx = None


def graph(arch, depth=3):
    tensors = shapes()
    for key, value in list(tensors.items()):
        if arch == "llama" and key.endswith(".bias"):
            del tensors[key]
        elif key.startswith("blk.0."):
            for i in range(1, depth):
                tensors[key.replace("blk.0.", f"blk.{i}.")] = value
    return dense_graph(arch, tensors, depth, 4, 6, 2, 1, 11)


class CausalStateTest(unittest.TestCase):
    def test_graph_and_cost(self):
        for arch in ("llama", "qwen2"):
            site = plan(graph(arch), 2, 136)
            self.assertEqual(site.source, "blk.1.ffn_norm")
            self.assertEqual(site.projection, "blk.1.ffn_down.weight")
            self.assertEqual(site.state_bytes, 8)
            with self.assertRaises(ValueError):
                plan(graph(arch), 2, 135)
            with self.assertRaises(ValueError):
                plan(graph(arch, 1), 2, 136)
            with self.assertRaises(ValueError):
                plan(graph(arch), True, 136)

    @unittest.skipIf(mx is None, "MLX required")
    def test_fork_and_reset(self):
        site = plan(graph("qwen2"), 2, 136)
        p = initialize(site, 12)
        x = mx.arange(24, dtype=mx.float32).reshape(6, 4) / 20
        self.assertTrue(mx.all(scan(site, p, x)[0] == 0).item())
        p["output"] = mx.ones((4, 2))
        leading, prefix = scan(site, p, x[:3])
        saved = prefix.tolist()
        for tail in (x[3:], -x[3:], x[3:]):
            expected, end = scan(site, p, mx.concatenate([x[:3], tail]))
            actual, finish = scan(site, p, tail, prefix)
            self.assertEqual(leading.tolist(), expected[:3].tolist())
            self.assertEqual(actual.tolist(), expected[3:].tolist())
            self.assertEqual(end.tolist(), finish.tolist())
            self.assertEqual(saved, prefix.tolist())
            self.assertNotEqual(actual.tolist(), scan(site, p, tail)[0].tolist())
        with self.assertRaises(ValueError):
            scan(site, p, x, mx.zeros((1, 2)))
        with self.assertRaises(ValueError):
            scan(site, p, x[None])
        with self.assertRaises(ValueError):
            scan(site, {}, x)
