import random
import unittest

from experiments.arrival_clock import burst_size, scheduled
from experiments.audit_arrivals import by_window
from experiments.traffic import backlog


class ArrivalClockTests(unittest.TestCase):
    def test_whole_cohorts(self):
        config = dict(rate=8, burst=4)
        self.assertEqual([scheduled(i, config) for i in range(8)], [0]*4 + [.5]*4)
        self.assertEqual(scheduled(7, dict(rate=8)), .875)
        for invalid in (True, 0, -2, 2.5, 3, 16):
            with self.assertRaises(ValueError):
                burst_size(dict(burst=invalid), 8)
        with self.assertRaises(ValueError):
            by_window(dict(config=config, rows=[{}]*8), 2)

    def test_ties_and_carry(self):
        # Four at t=0. Three complete at t=1, one at t=2.25.
        # Four more at t=1. These all finish at t=1.5.
        rows = [dict(id=i,elapsed=dt,status=429) for i,dt in
                enumerate([1,1,2.25,1,.5,.5,.5,.5])]
        run = dict(config=dict(rate=4,burst=4), rows=rows)
        self.assertEqual(backlog(run), (5,250))
        w1,w2 = by_window(run,4,occupancy=True)
        self.assertEqual([w1["mean_outstanding"],w2["mean_outstanding"]],[4,3])
        self.assertEqual([w1["oldest_outstanding_ms"],w2["oldest_outstanding_ms"]],[1000,2000])

    def test_against_independent_intersections(self):
        rng = random.Random(925)
        for width in (1,2,4,8,16):
            for rate in (8,12.5,21):
                starts = [j/rate for j in range(0,96,width) for _ in range(width)]
                rows = [dict(id=i,status=429,elapsed=rng.choice((0,width/rate,rng.random()*2)))
                        for i in range(len(starts))]
                intervals = [(s,s+r["elapsed"]) for s,r in zip(starts,rows)]
                run = dict(config=dict(rate=rate,burst=width),rows=rows)
                peak,drain = backlog(run)
                self.assertEqual(peak,max(sum(a<=t<b for a,b in intervals) for t in starts))
                self.assertAlmostEqual(drain,1000*max(0,max(b for _,b in intervals)-96/rate))
                for j,w in enumerate(by_window(run,32,occupancy=True)):
                    left,right = 32*j/rate,32*(j+1)/rate
                    area = sum(max(0,min(right,b)-max(left,a)) for a,b in intervals)
                    self.assertAlmostEqual(w["mean_outstanding"],area/(right-left))
                    self.assertEqual(w["outstanding"],sum(a<right<b for a,b in intervals))


class BurstPlanTests(unittest.TestCase):
    def test_matched_order(self):
        from experiments.burst_trial import plan
        block = [dict(trace_ticks=True,trace_delivery=True,mixed=True,replicas=1,rate=12,
                      burst=b,active=a) for b,a in ((1,8),(8,8),(8,16),(8,16),(8,8),(1,8))]
        self.assertEqual(plan(block*2)["rate"],12)
        for key,value in (("rate",13),("active",32),("burst",1),("replicas",2),
                          ("trace_delivery",False),("trace_ticks",False)):
            changed = block.copy()
            changed[2] = dict(changed[2],**{key:value})
            with self.assertRaises(ValueError):
                plan(changed)
        for bad in ([],block[:-1],block[:3]*2):
            with self.assertRaises(ValueError):
                plan(bad)
