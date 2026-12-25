import unittest

from experiments.tenant_endurance import GAUGES, memory, verify


class EnduranceTests(unittest.TestCase):
    def test_drain_requires_exact_accounting(self):
        stats = dict.fromkeys(GAUGES, 0)
        stats.update(
            healthy=True,
            rejected=0,
            resident=64,
            reserved=64,
            accepted=4,
            cancelled=1,
            cancelled_decode=1,
            hits=192,
        )
        counts = {"completed": 3, "disconnected": 1, "private_only": 1}
        verify(stats, counts)
        for name in stats:
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                verify(
                    {**stats, name: False if name == "healthy" else stats[name] + 1},
                    counts,
                )

    def test_resident_memory_separates_peaks_from_drained_samples(self):
        samples = [
            dict.fromkeys(GAUGES, 0) | {"rss": i, "idle": True} for i in range(10, 18)
        ]
        samples.insert(1, dict.fromkeys(GAUGES, 1) | {"rss": 99, "idle": False})
        report = memory(samples)
        self.assertEqual(report["sampled_peak"], 99)
        self.assertEqual(report["sampled_peaks"]["queued"], 1)
        self.assertEqual(report["median_change"], 6)
        self.assertEqual(report["drained_final"], 17)
