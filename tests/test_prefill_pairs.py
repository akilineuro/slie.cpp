from copy import deepcopy
import unittest
from unittest.mock import patch

from experiments import prefill_pairs as study


def run(index,cap=0,traced=False):
    config=dict(mixed=True,first_ms=500,complete_ms=1500,rate=12,requests=16,
                trace_delivery=traced,trace_ticks=traced,prefill_budget=cap,
                decode_prefill_budget=0,backend="metal")
    build=dict(machine="a",system="b",release="c",python="d",threads="8",
               model_sha256="a"*64,engine_sha256="b"*64)
    rows=[dict(id=i,first=.1,elapsed=.2+index*.001,status=200,lag=.01) for i in range(16)]
    return dict(build=build,config=config,rows=rows,elapsed=2,peak_rss_bytes=10,
                summary=dict(on_time=16,tokens_per_second=12))


class PairTests(unittest.TestCase):
    def test_new_miss_among_still_late_requests(self):
        before,after=run(1),run(2)
        before["rows"][0]["elapsed"]=1.6
        before["rows"][1]["first"]=.7
        after["rows"][0].update(first=.6,elapsed=1.6)
        after["rows"][2]=dict(id=2,status=429,lag=.01,elapsed=.1)
        result=study.pair(before,after,dict(timely_rate=1),dict(timely_rate=2,windows_pass=True))
        self.assertEqual(result["changes"]["first"],dict(new=[0],recovered=[1]))
        self.assertEqual(result["changes"]["any"],dict(new=[2],recovered=[1]))
        self.assertFalse(result["passed"])

    @patch.object(study,"audit")
    @patch.object(study,"trace_work",return_value={})
    def test_reversed_pairs(self,*_):
        arms=[(0,False),(128,False),(128,True),(0,True)]
        runs=[run(j+1,*arm) for j,arm in enumerate(arms+arms[::-1])]
        result=study.compare(run(0),runs,8)
        for group in result["pairs"].values():
            self.assertEqual(len(group),2)
            self.assertTrue(all(p["candidate"]["budget"]==128 and p["original"]["budget"]==0
                                for p in group))
        self.assertFalse(result["passed"])  # No throughput improvement.
        for bad in (runs[:4],runs[::-1][:4]+runs[4:],runs[:4]*2,runs[:4]+runs[5:]+runs[4:5]):
            with self.assertRaises(ValueError):
                study.compare(run(0),bad,8)
        for key,value in (("rate",11),("trace_delivery",True),("prefill_budget",128)):
            bad=deepcopy(runs)
            bad[0]["config"][key]=value
            with self.assertRaises(ValueError):
                study.compare(run(0),bad,8)

    @patch.object(study,"stages",return_value=[])
    def test_cap_enforced_on_private_work(self,_):
        data=run(0,128,True)
        data["ticks"]=[[dict(prefill=128,decode=12)]]
        self.assertEqual(study.trace_work(data)["peak_prefill"],128)
        data["ticks"][0][0]["prefill"]=129
        with self.assertRaises(ValueError):
            study.trace_work(data)
