from copy import deepcopy
import unittest

from experiments.tick_trace import analyze


def example():
    def tick(start,end,n,visible):
        return dict(begin=start,end=end,prefill=3 if n==1 else 0,decode=int(n>1),
                    commands=1,missing=0,gpu_ns=1000000,events=[[0,n,visible]])
    return dict(config=dict(trace_ticks=True,replicas=1,rate=2,gap_ms=100),
                elapsed=.5,per_worker=[1],summary=dict(gap_misses=1),
                rows=[dict(id=0,status=200,count=3,prompt_tokens=67,cached=64,visible=[.11,.32])],
                ticks=[[tick(.02,.1,1,True),tick(.12,.16,2,False),tick(.18,.3,3,True)]])


def traced():
    data = example()
    data["config"]["trace_delivery"] = True
    data["rows"][0]["writes"] = [[1,.108],[3,.311]]
    for tick,when in zip(data["ticks"][0],(.095,.155,.297)):
        tick["native_return"] = when
    return data


class TraceTests(unittest.TestCase):
    def test_excluded_intervals(self):
        data = traced()
        for t in data["ticks"][0]:
            t.update(invalid=1,submit_ns=0,wake_ns=0,overlap=0,outside=1)
        data["ticks"][0][0].update(overlap=1,outside=0)
        data["ticks"][0][1].update(missing=1,gpu_ns=0,outside=0)
        totals = analyze(data)["totals"]
        self.assertEqual([totals[k] for k in ("overlap","outside","missing","invalid")],[1,1,1,3])
        for value in (True,-1,1,None):
            data["ticks"][0][0]["outside"] = value
            with self.assertRaises(ValueError):
                analyze(data)

    def test_split_times(self):
        data = traced()
        for t in data["ticks"][0]:
            t.update(submit_ns=3000000,wake_ns=500000,invalid=0)
        report = analyze(data)
        miss = report["missed_intervals"][0]
        self.assertEqual((miss["submit_ms"],miss["wake_ms"],miss["gpu_sum_ms"]),(6,1,2))
        self.assertEqual(report["totals"]["covered_submit_ns"],9000000)
        for change in (dict(invalid=1),dict(submit_ns=True),dict(wake_ns=-1),
                       dict(submit_ns=75000000),dict(missing=1,gpu_ns=0)):
            bad = deepcopy(data)
            bad["ticks"][0][0].update(change)
            with self.assertRaises(ValueError):
                analyze(bad)
        data["ticks"][0][1].update(invalid=1,wake_ns=0,submit_ns=0)
        partial = analyze(data)
        self.assertEqual(partial["totals"]["covered_commands"],2)
        self.assertEqual(partial["classes"]["decode"]["covered_ticks"],1)
        self.assertNotIn("wake_ms",partial["missed_intervals"][0])
        del data["ticks"][0][1]["wake_ns"]
        with self.assertRaises(ValueError):
            analyze(data)

    def test_visible_writes_with_buffered_token(self):
        report = analyze(traced())
        gap, = report["missed_intervals"]
        stats = report["stage_ms"]
        self.assertEqual(stats["first"]["chunks"],1)
        self.assertEqual(stats["later"]["total"]["p50"],23)
        self.assertAlmostEqual(gap["native_gap_ms"],202)
        self.assertAlmostEqual(gap["stage_change_ms"]["native_to_worker"],-2)
        self.assertAlmostEqual(gap["stage_change_ms"]["worker_to_write"],3)
        self.assertAlmostEqual(gap["stage_change_ms"]["write_to_client"],7)
        self.assertAlmostEqual(gap["native_gap_ms"]+sum(gap["stage_change_ms"].values()),
                               gap["gap_ms"])

    def test_reject_inconsistent_timestamps(self):
        for writes in ([],[[1,.108]],[[1,.108],[2,.31]],[[1,.108],[3,.33]],
                       [[1,.09],[3,.31]],[[1,.108],[3,float("nan")]]):
            data=traced()
            data["rows"][0]["writes"]=writes
            with self.subTest(writes=writes),self.assertRaises(ValueError):
                analyze(data)
        for native in (.12,.01,float("inf"),False,None):
            data=traced()
            data["ticks"][0][0]["native_return"]=native
            with self.subTest(native=native),self.assertRaises(ValueError):
                analyze(data)
        data=traced()
        data["config"]["trace_delivery"]=False
        with self.assertRaises(ValueError):
            analyze(data)

    def test_write_trace_warmup_and_duplicate(self):
        from experiments.arrival_load import WriteTrace
        trace=WriteTrace()
        self.assertIsNone(trace("warm"))
        trace.start=3
        trace.indices={"prompt":7}
        write=trace("prompt")
        write(3,3.5)
        self.assertEqual(trace.events,{7:[(3,.5)]})
        with self.assertRaises(ValueError):
            trace("prompt")

    def test_split_utf8_gap_decomposition(self):
        report=analyze(example())
        self.assertEqual(report["totals"]["prefill"],3)
        self.assertEqual(report["affected_ticks"],1)
        gap,=report["missed_intervals"]
        self.assertEqual(gap["commands"],2)
        self.assertAlmostEqual(gap["gap_ms"],210)
        self.assertAlmostEqual(gap["tick_ms"],160)
        self.assertAlmostEqual(gap["between_ms"],40)
        self.assertAlmostEqual(gap["delivery_change_ms"],10)

    def test_per_worker_clock_and_ids(self):
        data=example()
        data["config"].update(replicas=2,rate=100)
        data["per_worker"]=[1,1]
        data["summary"]["gap_misses"]=2
        data["rows"].append(dict(data["rows"][0],id=1))
        data["ticks"].append(deepcopy(data["ticks"][0]))
        for tick in data["ticks"][1]:
            tick["events"][0][0]=1
        self.assertEqual(analyze(data)["affected_ticks"],2)
        data["ticks"][1][-1]["events"][0][0]=0
        with self.assertRaises(ValueError):
            analyze(data)

    def test_width_accounting(self):
        data = example()
        data["ticks"][0][1]["prefill"] = 2
        data["rows"][0]["prompt_tokens"] += 2
        buckets = {(b["kind"], b["decode_rows"]): b for b in analyze(data)["widths"]}
        self.assertEqual(set(buckets), {("prompt", 0), ("mixed", 1), ("decode", 1)})
        self.assertAlmostEqual(sum(b["busy_fraction"] for b in buckets.values()), 1)
        self.assertAlmostEqual(buckets["mixed", 1]["worker_ms"], 40)
        self.assertEqual(buckets["mixed", 1]["prefill_tokens"], 2)
        self.assertEqual(buckets["decode", 1]["tick_ms"]["p95"], 120)

    def test_mixed_overlap_counts_distinct_worker_steps(self):
        from experiments.tick_trace import mixed_steps
        tick = dict(prefill=35,decode=3)
        workers = [[tick,tick,tick],[tick,tick]]
        # Two gaps on the same worker end at the same step, one spans two.
        misses = [dict(worker=0,after=i,through=2) for i in (0,1)]
        bucket, = mixed_steps(workers,misses)
        self.assertEqual(bucket,dict(prefill_tokens=35,decode_rows=3,ticks=5,
                                     overlapping_ticks=2,max_intervals=2))

    def test_page_timing_excludes_final_prompts(self):
        from experiments.tick_trace import page_steps
        ticks = example()["ticks"][0]
        for tick in ticks:
            tick["prefill"] = 64
        ticks[2]["prefill"] = 63
        ticks[1]["missing"] = 1
        isolated = dict(ticks[0], events=[], end=.05)
        stats = page_steps([ticks, [isolated]])
        self.assertEqual(stats["isolated"]["ticks"], 1)
        self.assertEqual(stats["isolated"]["wall_ms"]["p50"], 30)
        self.assertEqual(stats["with_decode"]["ticks"], 1)
        self.assertEqual(stats["with_decode"]["max_decode"], 1)
        self.assertIsNone(stats["with_decode"]["gpu_sum_ms"])
        self.assertEqual(page_steps([]), {})

    def test_invalid_trace(self):
        for field,value in [("begin",.09),("end",.4),("gpu_ns",-1),("commands",0),
                            ("missing",2),("decode",0),("prefill",1),
                            ("events",[[0,3,False]]),("events",[[0,2,True]])]:
            data=example()
            data["ticks"][0][1][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                analyze(data)
        data=example()
        data["rows"][0]["visible"][0]=.09
        with self.assertRaises(ValueError):
            analyze(data)

    def test_missing_gpu_timestamps(self):
        data=example()
        data["ticks"][0][0].update(gpu_ns=0,missing=1)
        self.assertEqual(analyze(data)["totals"]["missing"],1)


class DeliveryPairTests(unittest.TestCase):
    def test_matching_workload_and_trace_flags(self):
        from experiments.delivery_audit import validate
        plain,full = example(),traced()
        validate([plain,full,full,plain])
        for bad in ([],[plain],[plain,plain],[full,full]):
            with self.assertRaises(ValueError):
                validate(bad)
        full["config"]["rate"]+=1
        with self.assertRaises(ValueError):
            validate([plain,full])


def cpu_example():
    data = traced()
    data["config"]["backend"] = "cpu"
    for i,t in enumerate(data["ticks"][0]):
        for k in ("commands","missing","gpu_ns"):
            del t[k]
        t["chunks"] = [] if i else [[0,3]]
    return data


class CpuTraceTests(unittest.TestCase):
    def test_cpu_work_without_metal_profile(self):
        data = cpu_example()
        result = analyze(data)
        self.assertEqual(result["totals"], dict(prefill=3,decode=2))
        self.assertIsNone(result["classes"]["decode"]["gpu_sum_ms"])
        self.assertEqual(result["page_steps"], {})
        gap = result["cpu_gaps"]
        self.assertEqual(gap["native_late"], 1)
        self.assertEqual(gap["work_alone_late"], 1)
        span, = gap["intervals"]
        self.assertEqual((span["streams"],span["prefill"],span["decode"]), (1,0,2))
        self.assertAlmostEqual(span["native_interval_ms"],202)
        self.assertAlmostEqual(span["native_work_ms"]+span["between_calls_ms"],202)
        data["config"]["trace_delivery"] = False
        del data["rows"][0]["writes"]
        for t in data["ticks"][0]:
            del t["native_return"]
        self.assertNotIn("cpu_gaps", analyze(data))

    def test_shared_interval_counted_once(self):
        from experiments.tick_trace import cpu_gap_summary
        data = cpu_example()
        misses = analyze(data)["missed_intervals"]
        report = cpu_gap_summary(data["ticks"], misses + [dict(misses[0],request=1)], 180)
        self.assertEqual(report["native_late"], 2)
        self.assertEqual(report["work_alone_late"], 0)
        span, = report["intervals"]
        self.assertEqual((span["streams"],span["decode"]), (2,2))

    def test_cpu_rejects_wrong_backend_or_work(self):
        for bad in (dict(commands=0),dict(outside=0),dict(gpu_ns=10),dict(chunks=None),
                    dict(chunks=[[0,1],[0,2]]),dict(chunks=[[1,3]]),dict(chunks=[[0,2]]),
                    dict(prefill=65,chunks=[[0,65]])):
            data = cpu_example()
            data["ticks"][0][0].update(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze(data)
        data = cpu_example()
        data["rows"][0]["cached"] = 0
        with self.assertRaisesRegex(ValueError,"first emission"):
            analyze(data)


    def test_target_tracks_live_decoders(self):
        data = cpu_example()
        for bad in (1, True, -1, 65, 2.5):
            data["config"]["mixed_target"] = bad
            with self.assertRaisesRegex(ValueError, "mixed target"):
                analyze(data)
        data["config"]["mixed_target"] = 2
        data["ticks"][0][1].update(prefill=2,chunks=[[1,2]])
        with self.assertRaisesRegex(ValueError, "mixed target exceeded"):
            analyze(data)
        data["ticks"][0][1].update(prefill=0,chunks=[],decode=0)
        with self.assertRaisesRegex(ValueError, "decoder lost"):
            analyze(data)
        data["ticks"][0][1]["decode"] = 1
        self.assertEqual(analyze(data)["totals"]["decode"],2)


    def test_short_prompt_step_preserves_progress(self):
        from experiments.tick_trace import check_short_prompt_step
        rows = [dict(prompt_tokens=n+64,cached=64) for n in (10,6,2,2)]
        chunks = [(0,1),(1,1),(2,2),(3,2)]
        self.assertTrue(check_short_prompt_step(rows,chunks,dict(chunks),8))
        # A long request stays in the long group even near its last token.
        self.assertTrue(check_short_prompt_step(rows,chunks,[10,1,2,2],8))
        for bad in ([(0,2),(1,1),(2,2),(3,2)],[(0,1),(1,1),(2,1),(3,2)]):
            with self.assertRaises(ValueError):
                check_short_prompt_step(rows,bad,dict(bad),8)
        self.assertFalse(check_short_prompt_step(rows,[(0,2),(1,2)],[2,2],4))
        data=cpu_example()
        data["config"]["prefer_short_prompts"]=1
        with self.assertRaisesRegex(ValueError, "preference"):
            analyze(data)
