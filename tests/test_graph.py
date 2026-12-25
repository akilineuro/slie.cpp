"""Layout-to-graph checks without a checkpoint or optional MLX runtime."""

import unittest

from slie_cpp.graph import Graph, Operation, dense_graph, qwen2_graph


def shapes():
    data = {
        "token_embd.weight": (4, 11),
        "output_norm.weight": (4,),
        "blk.0.attn_norm.weight": (4,),
        "blk.0.ffn_norm.weight": (4,),
        "blk.0.attn_output.weight": (4, 4),
        "blk.0.ffn_down.weight": (6, 4),
        "blk.0.ffn_up.weight": (4, 6),
        "blk.0.ffn_gate.weight": (4, 6),
    }
    for kind, width in zip("qkv", (4, 2, 2), strict=True):
        data[f"blk.0.attn_{kind}.weight"] = (4, width)
        data[f"blk.0.attn_{kind}.bias"] = (width,)
    return data


def graph(data):
    return qwen2_graph(data, 1, 4, 6, 2, 1, 11)


class GraphTests(unittest.TestCase):
    def test_bindings(self):
        data = shapes()
        tied = graph(data)
        self.assertEqual(tied.nodes[-1].tensors, ("token_embd.weight",))
        self.assertEqual(len(tied.candidates), 7)
        data.update({"output.weight": (4, 11, 1), "output.bias": (11,)})
        self.assertEqual(
            graph(data).nodes[-1].tensors, ("output.weight", "output.bias")
        )
        data["blk.0.attn_k.weight"] = (4, 4)
        with self.assertRaises(ValueError):
            graph(data)

    def test_missing_and_extra(self):
        data = shapes()
        data["unknown"] = (4,)
        with self.assertRaises(ValueError):
            graph(data)
        del data["unknown"], data["blk.0.ffn_gate.weight"]
        with self.assertRaises(ValueError):
            graph(data)

    def test_llama_binding(self):
        data = {
            name: shape
            for name, shape in shapes().items()
            if not name.endswith(".bias")
        }
        llama = dense_graph("llama", data, 1, 4, 6, 2, 1, 11)
        self.assertEqual(llama.architecture, "llama")
        self.assertEqual(llama.candidates, graph(shapes()).candidates)
        self.assertEqual(sum(n.op == "rope_interleaved" for n in llama.nodes), 2)
        for arch, bad in [("qwen2", data), ("llama", shapes()), ("other", data)]:
            with self.assertRaises(ValueError):
                dense_graph(arch, bad, 1, 4, 6, 2, 1, 11)

    def test_dependencies(self):
        op = Operation("input", "constant", (), (), 1)
        add = Operation("sum", "add", ("input", "input"), (), 1)
        with self.assertRaises(ValueError):
            Graph("test", (add, op))
        with self.assertRaises(ValueError):
            Graph("test", (op, op))
        observed = []
        result = Graph("test", (op, add)).evaluate(
            lambda node, *args: sum(args) if args else 2,
            lambda node, x: observed.append(x),
        )
        self.assertEqual(result, 4)
        self.assertEqual(observed, [2, 4])


if __name__ == "__main__":
    unittest.main()
