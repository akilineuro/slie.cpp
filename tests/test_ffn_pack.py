import io
import unittest
from dataclasses import replace

from slie_cpp.ffn_growth import plan_growth
from test_ffn_growth import fixture

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class Packing(unittest.TestCase):
    def test_encodings(self):
        from slie_cpp.ffn_pack import pack
        rng = np.random.default_rng(882)
        rows = rng.normal(size=(4, 512)).astype("f")
        rows[:, 32:256] = 0
        rows[0] = 0
        for dtype, size, tolerance in [
            ("F32", 1024, 0), ("F16", 512, 0.002), ("BF16", 512, 0.016),
            ("Q5_0", 176, 0.15), ("Q4_K", 144, 0.30), ("Q6_K", 210, 0.07),
        ]:
            with self.subTest(dtype=dtype):
                raw, restored = pack(rows, dtype)
                self.assertEqual(len(raw), 8*size)
                self.assertTrue(np.all(restored[rows == 0] == 0))
                self.assertLessEqual(np.max(np.abs(restored-rows)), tolerance)
                self.assertEqual(raw, pack(rows, dtype)[0])

    def test_refuse(self):
        from slie_cpp.ffn_pack import pack, write_slices
        for x, kind in [(np.ones((3, 32)), "Q4_K"), (np.ones((2, 32)), "other"),
                        (np.full((1, 32), np.nan), "Q5_0"), (np.full((1, 32), 1e10), "F16")]:
            with self.assertRaises(ValueError):
                pack(x, kind)
        model = fixture()
        plan = plan_growth(model, 2, 96)
        values = {e.name:np.ones((2,4)) for e in plan.extensions}
        for p, v in [(replace(plan, added_width=3), values), (plan, {}),
                     (plan, {**values, plan.extensions[0].name:np.zeros((4,2))})]:
            with self.assertRaises(ValueError):
                write_slices(io.BytesIO(), model, p, "0"*64, v)
