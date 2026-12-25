import unittest

from experiments.capacity import estimate


class CapacityTest(unittest.TestCase):
    def test_example(self):
        result = estimate()
        self.assertEqual(result["KV bytes/token"], 131072)
        self.assertEqual(result["ideal maximum active requests"], 5)
        self.assertAlmostEqual(result["remaining GB (negative means deficit)"], -28.359738368)

    def test_cache_scales_with_kv_heads_and_context(self):
        key = "KV GB/request"
        self.assertEqual(estimate(kv_heads=4, tokens=16384)[key], estimate()[key])

    def test_exhaustion(self):
        self.assertEqual(estimate(learning=20)["ideal maximum active requests"], 0)

    def test_invalid(self):
        for args in (dict(tokens=0), dict(learning=-1), dict(runtime=float("nan"))):
            with self.assertRaises(ValueError):
                estimate(**args)

    def test_paged_prefix(self):
        args = dict(layers=24, kv_heads=2, head_dim=64, element_bytes=4, active=24, tokens=65)
        self.assertEqual(estimate(**args)["physical KV slots"], 1920)
        result = estimate(**args, shared_prefix=64)
        self.assertEqual(result["physical KV slots"], 448)
        self.assertEqual(result["KV GB for active requests"], 0.011010048)
        self.assertEqual(estimate(**args, shared_prefix=63)["shared KV slots"], 48)
        for kwargs in (dict(shared_prefix=-1), dict(shared_prefix=8193), dict(page_tokens=0)):
            with self.assertRaises(ValueError):
                estimate(**kwargs)

    def test_fully_shared(self):
        args = dict(tokens=64, shared_prefix=64)
        self.assertEqual(estimate(**args)["ideal maximum active requests"], float("inf"))
        self.assertEqual(estimate(**args, total=0)["ideal maximum active requests"], 0)

    def test_formats_include_row_scales(self):
        args = dict(total=(6 << 20) / 1e9, weights=0, runtime=0, learning=0, layers=24,
                    kv_heads=2, head_dim=64, active=54, shared_prefix=64, tokens=70)
        for fmt, cost, maximum, slots in [("fp32", 24576, 12, 256), ("bf16", 12288, 28, 512),
                                          ("fp8_e4m3fn", 6144, 60, 1024),
                                          ("int8", 6912, 52, 896), ("int4", 4608, 81, 1360)]:
            result = estimate(**args, kv_format=fmt)
            self.assertEqual(result["KV bytes/token"], cost)
            self.assertEqual(result["ideal maximum active requests"], maximum)
            self.assertEqual(result["KV slots within available budget"], slots)
        partial = estimate(kv_heads=1, head_dim=34, layers=1, kv_format="int8")
        self.assertEqual(partial["KV bytes/token"], 84)
        odd = estimate(kv_heads=1, head_dim=35, layers=1, kv_format="int4")
        self.assertEqual(odd["KV bytes/token"], 60)
        with self.assertRaises(ValueError):
            estimate(kv_format="unsupported")


class GGUFPlanTest(unittest.TestCase):
    layout = "Valid dense Qwen2 layout\nContext: 32768\nLayers: 24\nKV heads: 2\nHead width: 64"

    def test_metal_retrieval(self):
        from experiments.gguf_capacity import plan
        result = plan(self.layout, "metal", "fp32", 34240, 24, 32715, 32704)
        self.assertEqual(result["slots for requested batch"], 34240)
        self.assertEqual(result["KV bytes for requested batch"], 34240*24576)
        self.assertEqual(result["KV-limited request count"], 24)
        self.assertTrue(result["batch fits slot budget"])

    def test_partial_page_and_last_sample(self):
        from experiments.gguf_capacity import plan
        result = plan(self.layout, "cpu", "int8", 447, 24, 81, 65)
        self.assertEqual(result["pool slots after page rounding"], 432)
        self.assertEqual(result["slots for requested batch"], 448)
        self.assertFalse(result["batch fits slot budget"])

    def test_model_limits(self):
        from experiments.gguf_capacity import plan
        for tokens, shared in ((32769, 0), (64, 63), (64, -1), (1, 0)):
            with self.assertRaises(ValueError):
                plan(self.layout, "cpu", "bf16", 200000000, 20, tokens, shared)
