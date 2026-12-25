import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from audit_replay_contention import SECOND, fit_result, native, window


class ContentionAudit(unittest.TestCase):
    def test_native(self):
        ticks = [[3+i*2, 4+i*2, [[0, 1, "61", "length" if i == 4 else None, 8192, i+1]],
                  [1, 0, 8256, 8256] if i < 4 else [0, 0, 8192, 8192]] for i in range(5)]
        data = dict(requests=[[0, 1, 2]], ticks=ticks, hits=100,
                    metrics=dict(healthy=True, active=0, queued=0, cancelled=0,
                                 reserved=8192, resident=8192, hits=8292))
        args = ([[1]*8 for _ in range(8)], {1: (False, b"a")}, dict(length=8192, limit=1, slots=8256))
        events, peak = native(data, *args)
        self.assertEqual((len(events[0]), peak), (5, 1))
        for key, value in enumerate([1, 2, "62", "length", 8191, 2]):
            bad = copy.deepcopy(data)
            bad["ticks"][0][2][0][key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                native(bad, *args)
        for key, value in [(0, 1), (1, 2), (3, [0, 0, 8192, 8192]), (3, [1, 0, 8257, 8257])]:
            bad = copy.deepcopy(data)
            bad["ticks"][0][key] = value
            with self.assertRaises(RuntimeError):
                native(bad, *args)
        data["metrics"]["hits"] -= 1
        with self.assertRaises(RuntimeError):
            native(data, *args)

    def test_fit(self):
        cfg = dict(window=[2*SECOND, 10*SECOND], fit_start=SECOND, threads=4)
        expected = dict(fit={"loss": "2"}, digest="x")
        work = dict(begin=SECOND, end=11*SECOND, digest="x", report=dict(loss="2", replay_lanes="4"),
                    memory="123 maximum resident set size\n43 peak memory footprint\n")
        self.assertEqual(fit_result("parallel", work, expected, cfg)["seconds"], 10)
        for patch in [dict(begin=3*SECOND), dict(end=9*SECOND), dict(digest="y"),
                      dict(report=dict(loss="3", replay_lanes="4")), dict(report=expected["fit"])]:
            with self.assertRaises(RuntimeError):
                fit_result("parallel", work | patch, expected, cfg)
        for mode in ["idle", "serial"]:
            with self.assertRaises(RuntimeError):
                fit_result(mode, work, expected, cfg)

    def test_window(self):
        cfg = dict(rate=12, total=288, first_ms=500, completion_ms=2000)
        sample = dict(first=SECOND//2, complete=2*SECOND, worst_gap=SECOND//10)
        results = {i: sample for i in [26, 27, 122, 123]}
        results[122] = sample | dict(first=SECOND//2+1)
        stats = window(results, cfg, 2*SECOND, 10*SECOND)
        self.assertEqual((stats["offers"], stats["accepted"], stats["timely"]), (96, 2, 1))
        self.assertEqual(stats["worst_gap"], 100)

    def test_matched_stages(self):
        from audit_replay_contention import paired_stages
        cfg = dict(rate=12, total=288, window=[2*SECOND, 10*SECOND], order=["idle", "parallel"])
        sample = dict(client=0, dispatch=0, engine=SECOND//4, delivery=0, first=SECOND//4, complete=SECOND)
        rows = [{26: {}, 27: sample, 30: {}}, {26: {}, 27: sample, 123: {}}]
        first, second = paired_stages(rows, cfg)
        self.assertEqual(first, second)
        self.assertEqual((first["count"], first["after_first"], first["total"]), (1, 750, 1000))
        rows[0][27] = sample | dict(first=0)
        with self.assertRaises(RuntimeError):
            paired_stages(rows, cfg)
        del rows[0][27]
        with self.assertRaises(RuntimeError):
            paired_stages(rows, cfg)
