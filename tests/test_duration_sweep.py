from types import SimpleNamespace
import unittest

from experiments.arrival_load import summarize
from experiments.audit_arrivals import audit
from experiments.duration_sweep import evaluate, windows


def sample(n, duration, late=None):
    args = SimpleNamespace(model="q",backend="metal",kv_format="bf16",requests=n,
                           active=8,rate=4,first_ms=500,complete_ms=1500,mixed=True)
    rows = [dict(id=i,lag=.01,status=200,count=1,digest=str(i),cached=64 if i%2==0 else 0,
                 first=.6 if i==late else .1,elapsed=.8 if i==late else duration,
                 prompt_tokens=300 if i%8 in (0,5) else 80) for i in range(n)]
    timings = [(.01,.1,.1)]*n
    elapsed = n/args.rate+1
    return dict(config=vars(args),rows=rows,elapsed=elapsed,timing_seconds=timings,
                summary=summarize(args,rows,timings,elapsed),
                build=dict(machine="m",system="x",release="1",python="3",threads="1",
                           model_sha256="a"*64,engine_sha256="b"*64),
                final=dict(active=0,queued=0,resident=64,reserved=64,peak_active=2))


class DurationTests(unittest.TestCase):
    def test_paired_completion_deltas_follow_build_in_both_orders(self):
        from experiments.paired_arrivals import compare
        runs = [sample(16, t) for t in (.4, .3, .2, .6)]
        for i, run in enumerate(runs):
            run["peak_rss_bytes"] = 100
            if i in (1, 2):
                run["build"]["engine_sha256"] = "c"*64
        report = compare(sample(16, .5), runs, window_requests=8)
        for group in ("short", "long"):
            metrics = [pair[group]["completion"] for pair in report["paired_latency"]]
            self.assertEqual([m["delta_ms"]["p50"] for m in metrics], [-100, -400])
            self.assertTrue(all(m["faster"] == m["matched"] > 0 for m in metrics))

    def test_response_progress_across_windows(self):
        run = sample(24, .2)
        # First event exactly on the boundary, completion in the last window.
        run["rows"][0].update(first=2., elapsed=4.25)
        run["rows"][5].update(first=1., elapsed=2.75)
        run["rows"][7] = dict(id=7, status=429, elapsed=.5)
        run["rows"][8].update(first=0., elapsed=0.)
        first, second, last = windows(run, 8, split_cache=True)
        self.assertEqual(first["progress"]["long_shared"],
                         dict(first_events=1, completed=0, rejected=0, awaiting_response=0, streaming=1))
        self.assertEqual(first["progress"]["long_private"]["awaiting_response"], 1)
        self.assertEqual(first["progress"]["short_private"]["awaiting_response"], 1)
        self.assertEqual(second["progress"]["short_private"]["rejected"], 1)
        self.assertEqual(second["progress"]["long_private"]["first_events"], 2)
        self.assertEqual(second["progress"]["long_private"]["completed"], 2)
        self.assertEqual(last["progress"]["long_shared"]["completed"], 2)
        for w in (first, second, last):
            self.assertEqual(sum(p["streaming"]+p["awaiting_response"] for p in w["progress"].values()),
                             w["outstanding"])

    def test_progress_with_bursts(self):
        import random
        rng = random.Random(147)
        for burst in (1, 2, 8):
            run = sample(48, .2)
            run["config"]["burst"] = burst
            for r in run["rows"]:
                r["first"] = rng.randint(0, 12)/4
                r["elapsed"] = r["first"] + rng.randint(0, 12)/4
            for j, w in enumerate(windows(run, 8)):
                right = (j+1)*2
                for label, p in w["progress"].items():
                    arrivals = [(r["id"]//burst*burst/4, r) for r in run["rows"][:8*(j+1)]
                                if (r["prompt_tokens"] >= 256) == (label == "long")]
                    waiting = sum(t+r["first"]>right for t,r in arrivals)
                    live = sum(t+r["first"]<=right<t+r["elapsed"] for t,r in arrivals)
                    self.assertEqual((p["awaiting_response"],p["streaming"]), (waiting,live))

    def test_mean_integrates_carryover(self):
        run=sample(24,.25)
        run["rows"][1]["elapsed"]=5.5
        run["rows"][7]["elapsed"]=.6
        run["rows"][14]["elapsed"]=.5
        for j,win in enumerate(windows(run,8)):
            left,right=j*2,j*2+2
            intervals=[(i/4,i/4+r["elapsed"]) for i,r in enumerate(run["rows"])]
            area=sum(max(0,min(right,y)-max(left,x)) for x,y in intervals)
            self.assertAlmostEqual(win["mean_outstanding"],area/2)
            age = max((right-x for x,y in intervals if x<right<y), default=0)
            self.assertAlmostEqual(win["oldest_outstanding_ms"],age*1000)
            self.assertEqual(win["outstanding"],sum(x<right<y for x,y in intervals))

    def test_reject_local_miss_hidden_by_average(self):
        d=evaluate(sample(32,.2),[sample(16,.21),sample(32,.22,late=31)],8,.95,1)
        self.assertTrue(d["durations"][1]["overall"]["qualified"])
        self.assertAlmostEqual(d["durations"][1]["worst_window_fraction"]["short"],5/6)
        self.assertFalse(d["passed"])

    def test_window_cache_split_exposes_private_miss(self):
        samples = [sample(16,.21), sample(32,.22,late=31)]
        self.assertTrue(evaluate(sample(32,.2), samples, 8, .8, 1)["passed"])
        d = evaluate(sample(32,.2), samples, 8, .8, 1, split_cache=True)
        self.assertFalse(d["passed"])
        self.assertTrue(d["durations"][1]["overall"]["qualified"])
        self.assertAlmostEqual(d["durations"][1]["worst_window_fraction"]["short_private"], 2/3)
        with self.assertRaisesRegex(ValueError, "every window"):
            windows(samples[0], 4, split_cache=True)

    def test_prefix_must_be_explicit_and_match(self):
        ref=sample(32,.2)
        trial=sample(16,.21)
        with self.assertRaises(ValueError):
            audit(trial,ref)
        audit(trial,ref,allow_prefix=True)
        with self.assertRaises(ValueError):
            audit(ref,trial,allow_prefix=True)
        trial["rows"][-1]["digest"]="bad"
        with self.assertRaises(ValueError):
            audit(trial,ref,allow_prefix=True)

    def test_unmatched_trials_and_clipped_replays(self):
        ref=sample(32,.2)
        for runs in ([sample(16,.21),sample(32,.21)], [sample(16,.2),sample(32,.22)],
                     [sample(16,.21),sample(32,.22),sample(32,.23)], [sample(16,.21)]):
            with self.assertRaises(ValueError):
                evaluate(ref,runs,8,1,1)
        for group,key in (("build","machine"),("config","active")):
            altered=sample(32,.22)
            altered[group][key]="other" if group=="build" else 7
            with self.assertRaises(ValueError):
                evaluate(ref,[sample(16,.21),altered],8,1,1)

    def test_window_shape(self):
        for size in (0,-1,1,5,16):
            with self.assertRaises(ValueError):
                windows(sample(16,.2),size)

    def test_occupancy_against_interval_intersection(self):
        import random
        rng=random.Random(425)
        for rate in (3,7.25,12,50):
            for _ in range(100):
                rows=[dict(id=j,status=429,elapsed=rng.choice((0,1/rate,8/rate,rng.random()*64/rate)))
                      for j in range(96)]
                d=dict(rows=rows,config=dict(rate=rate))
                intervals=[(r["id"]/rate,r["id"]/rate+r["elapsed"]) for r in rows]
                for k,w in enumerate(windows(d,8)):
                    start,end=8*k/rate,8*(k+1)/rate
                    live=[x for x,y in intervals if x<end<y]
                    self.assertEqual(len(live),w["outstanding"])
                    self.assertAlmostEqual(1000*(end-min(live,default=end)),w["oldest_outstanding_ms"])
                    area=sum(max(0,min(y,end)-max(x,start)) for x,y in intervals)
                    self.assertAlmostEqual(area/(end-start),w["mean_outstanding"])
