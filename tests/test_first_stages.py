import unittest

from experiments.first_stages import stages, describe, STAGES, submission_profiler


def fixture():
    return dict(per_worker=[1],timing_seconds=[(.06,.39,.1)],config=dict(rate=2,trace_delivery=True,first_ms=500),
                rows=[dict(id=0,status=200,prompt_tokens=164,cached=64,lag=.01,
                           first=.52,writes=[[1,.51]],visible=[.52])],
                ticks=[[dict(missing=0,gpu_ns=100000000,invalid=0,decode=0,begin=.1,native_return=.25,prefill=64,chunks=[[0,64]],events=[],first=[]),
                        dict(missing=0,gpu_ns=100000000,invalid=0,decode=0,begin=.26,native_return=.29,prefill=0,chunks=[],events=[],first=[]),
                        dict(missing=0,gpu_ns=100000000,invalid=0,decode=0,begin=.3,end=.5,native_return=.49,prefill=36,chunks=[[0,36]],
                             events=[[0,1,True]],first=[[0,.04,60000000,390000000]])]])


class FirstStagesTests(unittest.TestCase):
    def test_submission_overlap(self):
        split=submission_profiler(fixture()["ticks"][0])
        # Launch in the first step and submit partway through the third.
        parts=split(.1,.05,.4)
        self.assertAlmostEqual(parts["worker_overlap"],.10+.03+.10)
        self.assertAlmostEqual(parts["other_submission"],.02)
        self.assertAlmostEqual(sum(parts.values()),.3)
        for start,end in ((0,.1),(.25,.26),(.49,.6),(.2,.2)):
            self.assertAlmostEqual(split(start,0,end)["worker_overlap"],0)
        self.assertAlmostEqual(split(0,0,1)["worker_overlap"],.37)
        self.assertEqual(submission_profiler([])(0,0,.1)["other_submission"],.1)

    def test_submission_bad_clock(self):
        for start,end in ((.24,.3),(.3,.29),(.3,float("nan"))):
            ticks=fixture()["ticks"][0]
            ticks[1].update(begin=start,native_return=end)
            with self.assertRaises(ValueError):
                submission_profiler(ticks)
        for lag in (-.1,.2,float("nan")):
            with self.assertRaises(ValueError):
                submission_profiler([])(0,lag,.1)

    def test_prompt_span(self):
        r=stages(fixture())[0]
        self.assertAlmostEqual(r["launch_lag"],.01)
        self.assertEqual(r["worker_overlap"],0)
        self.assertAlmostEqual(r["other_submission"],.03)
        self.assertEqual(r["steps"],2)
        self.assertEqual(r["skipped"],1)
        self.assertAlmostEqual(r["prompt_ticks"],.34)
        self.assertAlmostEqual(r["between_ticks"],.05)
        self.assertAlmostEqual(r["wait_for_work"],.06)
        self.assertAlmostEqual(sum(r[k] for k in STAGES),.52)
        self.assertAlmostEqual(sum(r["delivery"].values()),r["after_token"])
        self.assertEqual(describe([r],500)["over_before_delivery"],0)

    def test_cpu_first_event_without_command_times(self):
        data = fixture()
        data["config"]["backend"] = "cpu"
        for t in data["ticks"][0]:
            for k in ("missing", "gpu_ns", "invalid"):
                del t[k]
        record, = stages(data)
        self.assertAlmostEqual(record["prompt_ticks"], .34)
        self.assertIsNone(record["gpu_seconds"])
        self.assertIsNone(record["invalid_splits"])
        self.assertEqual(describe([record],500)["complete_splits"], 0)

    def test_reject_misattribution(self):
        for bad in (dict(chunks=[[0,35]]),dict(chunks=[[0,35],[0,1]]),
                    dict(first=[]),dict(first=[[0,.11,1,1]]),
                    dict(first=[[0,.05,-1,1]]),dict(first=[[0,.03,1,500000000]])):
            data=fixture()
            data["ticks"][0][-1].update(bad)
            with self.assertRaises(ValueError):
                stages(data)
        data=fixture()
        data["rows"][0]["cached"]=0
        with self.assertRaises(ValueError):
            stages(data)

    def test_incomplete_gpu_intervals(self):
        data=fixture()
        self.assertEqual(describe(stages(data),500)["gpu_sum_ms"]["p50"],200)
        data["ticks"][0][0].update(missing=1,invalid=1,gpu_ns=0)
        self.assertIsNone(describe(stages(data),500)["gpu_sum_ms"])

    def test_wrong_native_timing(self):
        data=fixture()
        data["timing_seconds"][0]=(.06,.38,.1)
        with self.assertRaises(ValueError):
            stages(data)

    def test_cross_worker_chunks(self):
        data=fixture()
        data["per_worker"]=[1,0]
        data["ticks"].append([data["ticks"][0].pop(0)])
        with self.assertRaises(ValueError):
            stages(data)

    def test_nonvisible_first_token(self):
        data=fixture()
        data["rows"][0]["writes"][0][0]=2
        self.assertFalse(stages(data)[0]["direct"])
