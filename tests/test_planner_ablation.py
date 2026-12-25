import unittest
from array import array

from experiments.ablation_report import diagnostic
from experiments.planner_ablation import families, partition


class OfflineAblation(unittest.TestCase):
    def test_discover(self):
        attn = "blk.5.attn_k.weight"
        ffn = "blk.10.ffn_gate.weight"
        self.assertEqual(families([ffn, attn]), {"attn": attn, "ffn": ffn})
        for bad in ([attn], [attn, ffn, ffn], [attn, "../blk.5.ffn_down.weight"]):
            with self.assertRaises(ValueError):
                families(bad)

    def test_partition(self):
        original = array("f", [0, 3, 0, -4])
        parts, stats = partition(original, [1, 2], [1, 3])
        self.assertEqual(stats, {"count": 1, "total": 2, "energy_share": 0.36})
        self.assertEqual(parts["shared"].tolist(), [0, 3, 0, 0])
        self.assertEqual(parts["fresh"].tolist(), [0, 0, 0, -4])
        self.assertEqual(original.tolist(), [0, 3, 0, -4])

    def test_bad_masks(self):
        for old, now in (
            ([1], [1, 1]),
            ([1], [-1, 1]),
            ([3], [0, 1]),
            ([1], [0, 1]),
            ([0], [0, 1, 2]),
            ([1, 2], [1, 2]),
        ):
            with self.assertRaises(ValueError):
                partition([0, 1, 2], old, now)
        with self.assertRaises(ValueError):
            partition([float("nan"), 1], [0], [0, 1])

    def test_compare(self):
        def examples(bits):
            return [{"ok": x == "1", "nll": float(x)} for x in bits]

        rows = {
            k: examples(bits)
            for k, bits in {
                "base": "000000",
                "A": "111111",
                "zero": "111110",
                "attn": "010101",
                "ffn": "100111",
                "both": "000011",
            }.items()
        }
        d = diagnostic(rows)
        self.assertEqual(
            d["flips"],
            {
                "attn": [0],
                "ffn": [1],
                "either": [2, 5],
                "joint": [3],
                "format": [5],
                "rescued": [4],
            },
        )
        self.assertEqual(d["retained"]["both"], [4, 5])
        self.assertGreater(d["mean_abs_interaction_nats"], 0)
        rows["attn"].pop()
        with self.assertRaises(ValueError):
            diagnostic(rows)
