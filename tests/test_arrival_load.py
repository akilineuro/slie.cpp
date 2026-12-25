import unittest
from types import SimpleNamespace

from experiments.arrival_load import summarize, workload
from slie_cpp import Event


class ArrivalTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(rate=2, requests=4, first_ms=500, complete_ms=1500)
        self.rows = [dict(id=i, status=200, lag=.001, first=.5, elapsed=1.5, count=4)
                     for i in range(3)]
        self.rows[1]["first"] = .501
        self.rows[2]["elapsed"] = 1.501
        self.rows.append(dict(id=3, status=429, lag=.002, elapsed=.003))
        self.timings = [(.1,.2,.3)]*3

    def test_deadlines_include_queue_and_drain(self):
        result = summarize(self.args,self.rows,self.timings,2.5)
        self.assertEqual([result[k] for k in ("offered","completed","on_time","late","rejected")],
                         [4,3,1,2,1])
        self.assertEqual(result["on_time_per_second"],.4)
        self.assertEqual(result["drain_seconds"],.5)
        self.assertEqual(result["queue_ms"]["p95"],100)
        self.assertEqual(result["tokens_per_second"],4.8)
        self.assertEqual(summarize(self.args,self.rows,self.timings,1.6)["on_time_per_second"],.5)

    def test_deadline_overlap_and_fixed_tail(self):
        from experiments.audit_arrivals import deadline_breakdown
        self.args.gap_ms = 125
        self.rows[0]["visible"] = [.5, .625]
        self.rows[1].update(visible=[.501, .8], elapsed=1.9)
        self.rows[2].update(visible=[.5], elapsed=2.01)
        result = deadline_breakdown(dict(config=vars(self.args), rows=self.rows))
        self.assertEqual(result["outcomes"], {"on_time":1, "first+completion+gap":1,
                                              "completion":1, "rejected":1})
        self.assertEqual(result["late_even_with_instant_start"], 2)
        self.args.gap_ms = None
        self.rows[2]["elapsed"] = 2.
        result = deadline_breakdown(dict(config=vars(self.args), rows=self.rows))
        self.assertEqual(result["late_even_with_instant_start"], 0)

    def test_gap_deadline_applies_per_stream(self):
        from experiments.audit_arrivals import by_length, by_window
        self.args.gap_ms = 125
        self.rows[0]["visible"] = [.5, .625, .75]
        self.rows[1]["visible"] = [.501]
        self.rows[2]["visible"] = []
        data = dict(config=vars(self.args), rows=self.rows)
        result = summarize(self.args, self.rows, self.timings, 2.5)
        self.assertEqual((result["gaps"],result["streams_with_gaps"]), (2,1))
        self.assertEqual(result["gap_ms"]["p95"],125)
        self.assertEqual(result["gap_misses"],0)
        self.assertEqual(result["on_time"],1)
        self.rows[0]["visible"].append(1.)
        result = summarize(self.args, self.rows, self.timings, 2.5)
        self.assertEqual(result["gap_misses"],1)
        self.assertEqual(result["worst_gap_ms"]["max"],250)
        self.assertEqual(result["on_time"],0)
        self.assertEqual(by_length(data)["short"]["late"],3)
        self.assertEqual(by_window(data,4)[0]["late"],3)
        self.args.gap_ms = None
        self.assertEqual(summarize(self.args,self.rows,self.timings,2.5)["on_time"],1)

    def test_empty_and_invalid_gap_samples(self):
        self.args.gap_ms = 100
        for r in self.rows[:3]:
            r["visible"] = []
        result = summarize(self.args,self.rows,self.timings,2.5)
        self.assertIsNone(result["worst_gap_ms"])
        self.assertIsNone(result["gap_ms"])
        self.rows[0]["digest"] = "nonempty"
        for times in (None, [], ["x"], [.49], [.5,.75,.6], [.5,1.51], [.5,float("nan")], [.5]*5):
            self.rows[0]["visible"] = times
            with self.assertRaises(ValueError):
                summarize(self.args,self.rows,self.timings,2.5)

    def test_output_cap_and_deadline_identity(self):
        from copy import deepcopy
        from experiments.audit_arrivals import audit
        self.assertEqual(workload(1,True,64)["max_tokens"],64)
        self.assertEqual(workload(1,True)["max_tokens"],8)
        args = SimpleNamespace(requests=1,rate=1,first_ms=500,complete_ms=1500,
                               gap_ms=500,active=1,max_tokens=64,model="q",backend="cpu",kv_format="fp32")
        rows = [dict(id=0,status=200,lag=.01,first=.2,visible=[.2,.3],elapsed=.4,count=64,digest="a")]
        timings = [(.01,.12,.2)]
        ref = dict(config=vars(args),rows=rows,timing_seconds=timings,elapsed=1,
                   summary=summarize(args,rows,timings,1),
                   final=dict(active=0,queued=0,resident=64,reserved=64,peak_active=1))
        audit(ref,ref)
        for key in ("gap_ms","max_tokens"):
            changed=deepcopy(ref)
            changed["config"][key]+=1
            with self.assertRaisesRegex(ValueError,"different generation"):
                audit(changed,ref)

    def test_classes_include_rejections(self):
        from experiments.audit_arrivals import by_length
        data = dict(config=dict(vars(self.args), mixed=True), rows=self.rows)
        result = by_length(data)
        self.assertEqual(result["long"], dict(offered=1,on_time=1,late=0,rejected=0))
        self.assertEqual(result["short"], dict(offered=3,on_time=0,late=2,rejected=1))
        data["config"]["mixed"] = False
        self.assertEqual(by_length(data)["short"]["offered"], 4)

    def test_latency_excludes_rejections_and_marks_empty_classes(self):
        from experiments.audit_arrivals import by_length
        data = dict(config=dict(vars(self.args), mixed=True), rows=self.rows)
        report = by_length(data, latency=True)
        self.assertEqual(report["short"]["first_ms"]["p95"], 501)
        self.assertEqual(report["short"]["completion_ms"]["p95"], 1501)
        self.assertEqual(report["long"]["first_ms"]["p95"], 500)
        data["rows"] = self.rows[1:]
        self.assertIsNone(by_length(data, latency=True)["long"]["first_ms"])

    def test_outstanding_includes_previous_windows(self):
        from experiments.audit_arrivals import by_window
        data = dict(config=vars(self.args), rows=self.rows)
        # At 1.5 s the first response has just finished. The fast 429 at
        # 1.503 s arrives before both late responses from the first window.
        self.assertEqual(by_window(data, 3), [
            dict(offered_through=3, on_time=1, late=2, rejected=0, outstanding=2),
            dict(offered_through=4, on_time=0, late=0, rejected=1, outstanding=1)])
        with self.assertRaises(ValueError):
            by_window(data, 0)

    def test_incomplete_coverage(self):
        for rows,times in [(self.rows[:-1],self.timings), (self.rows,self.timings[:-1]),
                           (self.rows[:3]+[self.rows[0]],self.timings)]:
            with self.assertRaises(ValueError):
                summarize(self.args,rows,times,2)
        self.rows[3]["status"] = 503
        with self.assertRaises(ValueError):
            summarize(self.args,self.rows,self.timings,2)

    def test_event_identity_ignores_timing(self):
        event = (1,b"hi",7,5,1,"stop",0)
        self.assertEqual(Event(*event),Event(*event,500,800))
        self.assertNotEqual(workload(1)["prompt"],workload(2)["prompt"])

    def test_audit_detects_output_or_accounting_change(self):
        from copy import deepcopy
        from experiments.audit_arrivals import audit
        config = dict(vars(self.args), model="fixture",backend="cpu",kv_format="fp32",active=2)
        rows = [dict(id=i,status=200,lag=.001,first=.2,elapsed=.4,count=4,digest=str(i))
                for i in range(4)]
        timings = [(.01,.12,.2)]*4
        ref = dict(config=config,rows=rows,timing_seconds=timings,elapsed=2,
                   summary=summarize(self.args,rows,timings,2),
                   final=dict(active=0,queued=0,resident=64,reserved=64,peak_active=2))
        audit(ref,ref)
        truncated = deepcopy(ref)
        truncated["elapsed"] = 1.6
        truncated["summary"] = summarize(self.args,rows,timings,1.6)
        with self.assertRaisesRegex(ValueError, "HTTP timing"):
            audit(truncated,ref)
        undrained = deepcopy(ref)
        undrained["config"]["routing_weight"] = 0
        undrained["final"]["pending_prefill"] = 1
        with self.assertRaisesRegex(ValueError, "undrained"):
            audit(undrained,ref)
        for key,field,value in [("summary","on_time",0),("final","queued",1),("config","model","other")]:
            bad = deepcopy(ref)
            bad[key][field] = value
            with self.assertRaises(ValueError):
                audit(bad,ref)
        bad = deepcopy(ref)
        bad["rows"][0]["digest"] = "wrong"
        with self.assertRaisesRegex(ValueError,"changed completion"):
            audit(bad,ref)
