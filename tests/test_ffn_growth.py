import math
import unittest
from dataclasses import replace

from slie_cpp.ffn_growth import plan_growth
from slie_cpp.layout import ModelLayout, TensorLayout
from test_graph import shapes


def fixture(arch="qwen2", hidden=4, width=6):
    tensors = {}
    for name, shape in shapes().items():
        if arch == "llama" and name.endswith(".bias"):
            continue
        dims = tuple({4: hidden, 6: width, 2: hidden // 2}.get(i, i) for i in shape)
        tensors[name] = TensorLayout("F32", dims, 0, math.prod(dims) * 4)
    return ModelLayout(arch, "token_embd.weight", 0, 0, 1, 64, hidden, width,
                       2, 1, 11, True, 0, False, True, tensors)


class GrowthTests(unittest.TestCase):
    def test_dense(self):
        for arch in ("qwen2", "llama"):
            model = fixture(arch)
            plan = plan_growth(model, 2, 96)
            self.assertEqual((plan.added_width, plan.intermediate, plan.tensor_bytes), (2, 8, 96))
            self.assertEqual([e.axis for e in plan.extensions], [1, 1, 0])
            with self.assertRaisesRegex(ValueError, "96 additional"):
                plan_growth(model, 2, 95)

    def test_block_alignment(self):
        model = fixture(hidden=32, width=256)
        name = "blk.0.ffn_down.weight"
        model.tensors[name] = replace(model.tensors[name], dtype="Q4_K", bytes=144 * 32)
        cost = 32 * (144 + 2 * 256 * 4)
        for units in (1, 256, 257):
            blocks = 1 if units <= 256 else 2
            result = plan_growth(model, units, blocks * cost)
            self.assertEqual(result.added_width, 256 * blocks)
            self.assertEqual(result.tensor_bytes, blocks * cost)
            with self.assertRaises(ValueError):
                plan_growth(model, units, blocks * cost - 1)

    def test_invalid(self):
        model = fixture()
        for units in (0, True, -1, 2**32, 0.1):
            with self.assertRaises(ValueError):
                plan_growth(model, units, 2**50)
        name = "blk.0.ffn_up.weight"
        original = model.tensors[name]
        for change in ({"dtype": "unknown"}, {"bytes": 1}, {"dtype": "Q5_0"}):
            model.tensors[name] = replace(original, **change)
            with self.assertRaises(ValueError):
                plan_growth(model, 1, 1000)
