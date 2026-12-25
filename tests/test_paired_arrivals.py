from copy import deepcopy
import unittest

from experiments.paired_arrivals import transitions, validate_builds, paired_latency


class PairTests(unittest.TestCase):
    def setUp(self):
        build=dict(model_sha256="f"*64,engine_sha256="0"*64,threads="8",machine="a",
                   system="b",release="c",python="d")
        self.original=dict(build=build,config=dict(mixed=True,first_ms=100,complete_ms=200))
        self.candidate=deepcopy(self.original)
        self.candidate["build"]["engine_sha256"]="1"*64

    def test_pair_order(self):
        rows=[self.original,self.candidate,self.candidate,self.original]
        self.assertEqual(validate_builds(self.original,rows),("0"*64,"1"*64))
        for bad in (rows[:1],rows[:2]*2,rows[1:3],[self.original]*2):
            with self.assertRaises(ValueError):
                validate_builds(self.original,bad)
        for field,key in (("config","first_ms"),("build","threads"),("build","model_sha256")):
            changed=deepcopy(rows)
            changed[1][field][key]="x"
            with self.assertRaises(ValueError):
                validate_builds(self.original,changed)

    def test_rejections_count_as_offers(self):
        early=dict(status=200,first=.1,elapsed=.2)
        late=dict(early,elapsed=.201)
        rejected=dict(status=429)
        self.original["rows"]=[dict(row,id=i) for i,row in enumerate((rejected,early,late))]
        self.candidate["rows"]=[dict(row,id=i) for i,row in enumerate((early,rejected,early))]
        self.assertEqual(transitions(self.original,self.candidate),{
            "long":{"rejected_to_on_time":1},
            "short":{"on_time_to_rejected":1,"late_to_on_time":1}})
        self.candidate["rows"][1]["id"]=2
        with self.assertRaises(ValueError):
            transitions(self.original,self.candidate)

    def test_matched_latencies_and_thresholds(self):
        def stream(i, first, end, gap):
            times = [first] if gap is None else [first,first+gap]
            return dict(id=i,status=200,count=2,first=first,elapsed=end,lag=0,visible=times)
        for data in (self.original,self.candidate):
            data["config"].update(gap_ms=125)
        self.original["rows"] = [stream(0,.125,.5,.25), stream(1,.1,.2,.0625),
                                 stream(2,.05,.15,None), dict(id=3,status=429)]
        self.candidate["rows"] = [stream(0,.0625,.2,.125), stream(1,.125,.5,.25),
                                  stream(2,.05,.2,.125), stream(3,.05,.1,None)]
        result = paired_latency(self.original,self.candidate)
        long,short = result["long"],result["short"]
        for key in ("first","completion","worst_gap"):
            self.assertEqual(long[key]["recovered"],1)
            self.assertEqual(short[key]["newly_late"],1)
        self.assertEqual(short["offered"],3)
        self.assertEqual(short["first"]["matched"],2)
        self.assertEqual(short["first"]["slower"],1)
        self.assertEqual(short["worst_gap"]["matched"],1)
        self.assertEqual(long["worst_gap"]["delta_ms"]["p50"],-125.)
        self.assertEqual(short["worst_gap"]["delta_ms"]["p50"],187.5)
        reverse = paired_latency(self.candidate,self.original)
        self.assertEqual(reverse["long"]["worst_gap"]["newly_late"],1)
        self.assertEqual(reverse["long"]["worst_gap"]["delta_ms"]["p50"],125.)
        self.candidate["rows"][0]["visible"][1] = 0
        with self.assertRaises(ValueError):
            paired_latency(self.original,self.candidate)

    def test_no_shared_observation(self):
        self.original["rows"] = [dict(id=0,status=429)]
        self.candidate["rows"] = [dict(id=0,status=200,first=.1,elapsed=.2)]
        data = paired_latency(self.original,self.candidate)["long"]
        self.assertIsNone(data["first"]["delta_ms"])
        self.assertEqual(data["completion"]["matched"],0)
        self.assertNotIn("recovered",data["worst_gap"])

    def test_window_screen_counts_every_offer(self):
        from experiments.paired_arrivals import window_report
        sample=deepcopy(self.original)
        sample.update(peak_rss_bytes=100,elapsed=2,summary={"on_time":15})
        sample["config"]["rate"]=8
        sample["rows"]=[dict(id=i,status=200,first=.05,elapsed=.1) for i in range(16)]
        sample["rows"][0]=dict(id=0,status=429,elapsed=.01)
        report=window_report(sample,8,.90)
        self.assertFalse(report["passed"])
        self.assertEqual(report["worst_fraction"],dict(short=1,long=.5))
        self.assertEqual(report["timely_per_second"],7.5)
        self.assertEqual(report["drain_ms"],0)
        with self.assertRaises(ValueError):
            window_report(sample,8,0)
        sample["peak_rss_bytes"]=None
        with self.assertRaises(ValueError):
            window_report(sample,8,.90)
