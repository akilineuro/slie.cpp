import unittest

from benchmarks.mixed_gate import METRICS, summarize


class MixedGateTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "cached": cached,
                "gate": gate,
                "digest": "identical",
                "gates": 24,
                "wide": 24 if gate == 128 else 0,
                "peak_mib": 100 + i,
                **dict.fromkeys(METRICS, i),
            }
            for cached in (0, 128)
            for gate in (64, 128)
            for i in range(6)
        ]

    def test_medians_and_peak(self):
        report = summarize(self.rows)
        self.assertEqual(len(report), 4)
        for group in report:
            self.assertEqual(group["peak_mib"], 105)
            self.assertEqual(group["short_ms"], 2.5)

    def test_refuse_drift(self):
        for field in ("digest", "gates", "wide", "gate", "cached"):
            changed = [*self.rows[:-1], {**self.rows[-1], field: -1}]
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                summarize(changed)
        with self.assertRaises(RuntimeError):
            summarize(self.rows[:-1])
