import unittest
from experiments.traffic import compare, rank_workers


def run(rate, missed=None, duration=1):
    rows = [dict(id=i, status=429 if i == missed else 200, first=.1, elapsed=.2)
            for i in range(8)]
    return dict(config=dict(rate=rate, requests=8, mixed=True, first_ms=500, complete_ms=1500),
                rows=rows, elapsed=duration, summary=dict(on_time=8-int(missed is not None)))


class TrafficTests(unittest.TestCase):
    def test_long_rejection_is_not_hidden_by_short_completions(self):
        result = compare([run(8), run(8, 5)], .8, 2)
        self.assertIsNone(result["best_sampled_rate"])
        self.assertEqual(result["rates"][0]["worst_fraction"], dict(short=1, long=.5))

    def test_window_qualification_and_progress(self):
        data = run(4, duration=3)
        data["rows"][1].update(first=1.1, elapsed=1.2)
        data["rows"][2].update(elapsed=1.)
        self.assertTrue(rank_workers([data], .8, 1)["leaders"])
        result = rank_workers([data], .8, 1, window_requests=4)
        self.assertFalse(result["leaders"])
        entry = result["workers"][0]["rates"][0]
        self.assertEqual(entry["worst_fraction"]["short"], 5/6)
        self.assertEqual(entry["worst_window_fraction"]["short"], 2/3)
        self.assertEqual(entry["max_awaiting_response"]["short"], 1)
        self.assertEqual(entry["max_streaming"]["short"], 1)

    def test_window_coverage(self):
        for size in (0, 1, 3, 8):
            with self.assertRaises(ValueError):
                compare([run(4)], 1, 1, window_requests=size)

    def test_drain_and_slowest_repeat_count(self):
        result = compare([run(4), run(4), run(8), run(8, duration=3)], 1, 2)
        self.assertEqual(result["best_sampled_rate"], 4)
        self.assertEqual(result["rates"][0]["worst_on_time_per_second"], 4)
        self.assertAlmostEqual(result["rates"][1]["worst_on_time_per_second"], 8/3)

    def test_pending_limit_and_arrival_shape(self):
        first, other = run(8), run(8)
        other["config"]["pending_limit"] = 0
        self.assertEqual(len(rank_workers([first,other],1,2)["workers"]),1)
        other["config"]["pending_limit"] = 320
        self.assertEqual(len(rank_workers([first,other],1,1)["workers"]),2)
        other["config"]["burst"] = 4
        with self.assertRaises(ValueError):
            rank_workers([first,other],1,1)

    def test_short_prompt_preference(self):
        a,b=run(8),run(8)
        b["config"]["prefer_short_prompts"]=False
        self.assertEqual(len(rank_workers([a,b],1,2)["workers"]),1)
        b["config"]["prefer_short_prompts"]=True
        with self.assertRaises(ValueError):
            compare([a,b],1,2)
        self.assertEqual(len(rank_workers([a,b],1,1)["workers"]),2)

    def test_cpu_mixed_target(self):
        a,b=run(8),run(8)
        b["config"]["mixed_target"]=0
        self.assertEqual(len(rank_workers([a,b],1,2)["workers"]),1)
        b["config"]["mixed_target"]=32
        with self.assertRaises(ValueError):
            compare([a,b],1,2)
        self.assertEqual(len(rank_workers([a,b],1,1)["workers"]),2)

    def test_cpu_decode_reserve(self):
        first,other=run(8),run(8)
        other["config"]["decode_reserve"]=0
        self.assertEqual(compare([first,other],.95,2)["best_sampled_rate"],8)
        self.assertEqual(len(rank_workers([first,other],.95,2)["workers"]),1)
        other["config"]["decode_reserve"]=56
        with self.assertRaises(ValueError):
            compare([first,other],.95,2)
        self.assertEqual(len(rank_workers([first,other],.95,1)["workers"]),2)

    def test_lead_setting(self):
        first,other=run(8),run(8)
        for sample in (first,other):
            sample["config"]["max_bypasses"]=2
        other["config"]["prompt_lead_us"]=0
        self.assertEqual(compare([first,other],.95,2)["best_sampled_rate"],8)
        self.assertEqual(len(rank_workers([first,other],.95,2)["workers"]),1)
        other["config"]["prompt_lead_us"]=45000
        with self.assertRaises(ValueError):
            compare([first,other],.95,2)
        self.assertEqual(len(rank_workers([first,other],.95,1)["workers"]),2)

    def test_legacy_delivery_controls(self):
        first,other=run(8),run(8)
        other["config"]["trace_delivery"]=False
        self.assertEqual(compare([first,other],.95,2)["best_sampled_rate"],8)
        other["config"]["trace_delivery"]=True
        with self.assertRaises(ValueError):
            compare([first,other],.95,2)

    def test_legacy_metal_pages(self):
        first, other = run(8), run(8)
        first["config"].update(backend="metal")
        other["config"].update(backend="metal", metal_prefill_pages=None, metal_join_pages=False)
        self.assertEqual(compare([first,other], .95, 2)["best_sampled_rate"], 8)
        other["config"]["metal_join_pages"] = True
        with self.assertRaises(ValueError):
            compare([first,other], .95, 2)
        self.assertEqual(len(rank_workers([first,other],.95,1)["workers"]),2)
        other["config"]["metal_join_pages"] = False
        other["config"]["metal_prefill_pages"] = 4
        with self.assertRaises(ValueError):
            compare([first,other], .95, 2)

    def test_incomplete_or_mismatched_runs(self):
        other = run(8)
        other["config"]["mixed"] = False
        for samples in ([], [run(8)], [run(4), run(8)], [run(8), other], [run(0)]):
            with self.assertRaises(ValueError):
                compare(samples, .95, 2)

    def test_duplicate_logs_cannot_count_as_repeats(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from experiments.traffic import evaluate

        with TemporaryDirectory() as directory, patch("experiments.traffic.audit"):
            ref, first, second = [Path(directory)/name for name in ("ref", "first", "second")]
            ref.write_text(json.dumps(run(4)))
            first.write_text(json.dumps(run(8, 5)))
            second.write_text(json.dumps(run(8, 5, duration=2)))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                evaluate(ref, [first, second], .95, 2)

    def test_worker_ranking(self):
        a,b=run(8),run(8,5)
        a["config"]["active"]=4
        b["config"]["active"]=8
        report=rank_workers([a,b],.95,1)
        self.assertEqual([r["settings"] for r in report["leaders"]],[{"active":4}])
        self.assertEqual(rank_workers([b],.95,1)["leaders"],[])
        b["config"]["rate"]=4
        with self.assertRaises(ValueError):
            rank_workers([a,b],.95,1)
        b["config"]["rate"]=8
        with self.assertRaises(ValueError):
            rank_workers([a,b,b],.95,1)
        b["config"]["mixed"]=False
        with self.assertRaises(ValueError):
            rank_workers([a,b],.95,1)

    def test_worker_ties(self):
        a,b=run(8),run(8)
        b["config"]["queue"]=8
        self.assertEqual(len(rank_workers([a,b],1,1)["leaders"]),2)

    def test_build_checks(self):
        from experiments.traffic import check_build
        from experiments.arrival_load import provenance
        report=dict(build=provenance(__file__,__file__))
        check_build(report,report)
        check_build({}, {})
        for key in report["build"]:
            other=dict(build={**report["build"],key:"different"})
            with self.assertRaises(ValueError):
                check_build(other,report)
        for left,right in [({},report),(report,{}),({"build":None},{"build":None})]:
            with self.assertRaises(ValueError):
                check_build(left,right)
        for field in report["build"]:
            partial=dict(build=report["build"].copy())
            del partial["build"][field]
            with self.assertRaises(ValueError):
                check_build(partial,partial)

        legacy=dict(build={k:v for k,v in report["build"].items()
                           if k not in ("schema","serving_sha256","neon_disabled")})
        check_build(legacy,legacy)
        with self.assertRaises(ValueError):
            check_build(legacy,report)
        for field,value in (("schema",2.0),("serving_sha256","bad")):
            malformed=dict(build={**report["build"],field:value})
            with self.assertRaises(ValueError):
                check_build(malformed,malformed)

    def test_overlapping_deadline_misses(self):
        data=run(8,5)
        data["config"]["gap_ms"]=125
        for row in data["rows"]:
            if row["status"]==200:
                row.update(count=2,lag=0,visible=[.1,.2])
        data["rows"][0].update(first=.6,visible=[.6,.8],elapsed=2.)
        other=run(8)
        other["config"]["gap_ms"]=125
        for row in other["rows"]:
            row.update(count=2,lag=0,visible=[.1,.2])
        result=compare([data,other],.95,2)
        self.assertEqual(result["rates"][0]["worst_misses"],dict(first=1,completion=1,gap=1,rejected=1))
        self.assertIsNone(compare([run(8)],1,1)["rates"][0]["worst_misses"]["gap"])

    def test_class_throughput_and_process_memory(self):
        a,b=run(8,5),run(8,duration=2)
        a["peak_rss_bytes"]=100
        row=compare([a,b],.95,2)["rates"][0]
        self.assertIsNone(row["peak_rss_bytes"])
        self.assertEqual(row["worst_on_time_per_second_by_class"],dict(short=3,long=1))
        b["peak_rss_bytes"]=120
        self.assertEqual(compare([a,b],.95,2)["rates"][0]["peak_rss_bytes"],120)
        for invalid in (True,0,-1,2.5):
            b["peak_rss_bytes"]=invalid
            with self.assertRaises(ValueError):
                compare([a,b],.95,2)

    def test_memory_budget_and_outstanding(self):
        a,b=run(8),run(8)
        self.assertFalse(rank_workers([a,b],1,2,100)["leaders"])
        a["peak_rss_bytes"]=100
        self.assertFalse(rank_workers([a,b],1,2,100)["leaders"])
        b["peak_rss_bytes"]=99
        self.assertEqual(rank_workers([a,b],1,2,100)["leaders"][0]["worst_outstanding_at_end"],1)
        self.assertFalse(rank_workers([a,b],1,2,99)["leaders"])
        for limit in (True,0,-1,0.1):
            with self.assertRaises(ValueError):
                compare([a],1,1,limit)


class DrainTests(unittest.TestCase):
    def test_out_of_order_and_boundary(self):
        a=run(8)
        for r in a["rows"]:
            r["elapsed"]=.125
        a["rows"][0]["elapsed"]=1
        row=compare([a],1,1,max_drain_ms=0)["rates"][0]
        self.assertEqual(row["peak_outstanding"],2)
        self.assertEqual(row["worst_outstanding_at_end"],0)
        self.assertTrue(row["qualified"])

    def test_tail_from_earlier_request(self):
        a,b=run(8),run(8)
        b["rows"][1]["elapsed"]=1.125
        report=rank_workers([a,b],1,2,max_drain_ms=249)
        self.assertFalse(report["leaders"])
        row=report["workers"][0]["rates"][0]
        self.assertEqual(row["worst_drain_ms"],250)
        self.assertFalse(row["drain_ok"])
        self.assertEqual(compare([a,b],1,2,max_drain_ms=250)["best_sampled_rate"],8)

    def test_invalid_budget(self):
        for budget in (-1,False,float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                compare([run(8)],1,1,max_drain_ms=budget)


class BackfillWorkerTests(unittest.TestCase):
    def test_backfill_is_a_worker_setting(self):
        a,b=run(8),run(8)
        a["config"]["backend"]=b["config"]["backend"]="metal"
        b["config"]["metal_backfill"]=True
        with self.assertRaises(ValueError):
            compare([a,b],1,1)
        self.assertEqual(len(rank_workers([a,b],1,1)["workers"]),2)
        b["config"]["metal_backfill"]=False
        self.assertEqual(len(rank_workers([a,b],1,2)["workers"]),1)


class CacheClassTests(unittest.TestCase):
    def sample(self, missed=None):
        data = run(8, missed)
        for row in data["rows"]:
            if row["status"] == 200:
                row["cached"] = 0 if row["id"] % 2 else 64
        return data

    def test_private_rejection_fails_even_when_combined_passes(self):
        data = self.sample(1)
        self.assertEqual(compare([data], .8, 1)["best_sampled_rate"], 8)
        report = rank_workers([data], .8, 1, split_cache=True)
        self.assertFalse(report["leaders"])
        self.assertEqual(report["workers"][0]["rates"][0]["worst_fraction"],
                         dict(short_shared=1, short_private=2/3, long_shared=1, long_private=1))

    def test_each_repeat_and_long_stream_checked_separately(self):
        first, second = self.sample(), self.sample()
        second["rows"][0].update(first=.6, elapsed=.7)
        result = compare([first, second], .5, 2, split_cache=True)
        self.assertIsNone(result["best_sampled_rate"])
        self.assertEqual(result["rates"][0]["worst_fraction"]["long_shared"], 0)
        first["config"]["mixed"] = False
        row = compare([first], 1, 1, split_cache=True)["rates"][0]
        self.assertEqual(row["worst_fraction"], dict(short_shared=1, short_private=1))

    def test_coverage_and_cache_evidence(self):
        data = self.sample()
        data["rows"][0]["cached"] = 0
        with self.assertRaisesRegex(ValueError, "cache usage"):
            compare([data], 1, 1, split_cache=True)
        del data["rows"][0]["cached"]
        with self.assertRaisesRegex(ValueError, "cache usage"):
            compare([data], 1, 1, split_cache=True)
        data = self.sample()
        data["rows"] = data["rows"][:4]
        data["config"]["requests"] = 4
        with self.assertRaisesRegex(ValueError, "empty prompt class"):
            compare([data], 1, 1, split_cache=True)
