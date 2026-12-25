import copy
import unittest

from experiments.audit_churn import audit, compare
from experiments.churn import workload


def fixture(extra):
    rows,native = [],[]
    refs = [str(i)*64 for i in range(8)]
    for t,kind,index in workload(1,2,extra):
        row = dict(offset=t,kind=kind,index=index,sent=t,headers=t+.01,end=t+.03,status=200)
        job = dict(kind=kind,submitted=t+.005)
        if kind=="keep":
            usage = dict(prompt_tokens=80,completion_tokens=8,total_tokens=88,
                         prompt_tokens_details=dict(cached_tokens=64 if index==0 else 0))
            row.update(first=t+.02,digest=refs[index],usage=usage)
            job.update(generated=8,finished=t+.025,queue_ns=500000)
        else:
            job.update(cancelled=t+.04,phase=kind,generated=3 if kind=="decode" else 0,
                       progress=64 if kind=="prefill" else 0)
        rows.append(row)
        native.append(job)
    return dict(rows=rows,native=native,elapsed=1,refs=refs,rss_bytes=1048576,
                config=dict(seconds=1,rate=2,extra=extra,active=4,queue=2,backend="metal"),
                peak=dict(active=2,queued=1,resident=128,reserved=256,pending_prefill=15),
                final=dict(resident=64,reserved=64,capacity=2112,active=0,queued=0,pending_prefill=0))


class Traffic(unittest.TestCase):
    def test_same_load_with_declared_cancellations(self):
        pair = compare(fixture(0),fixture(2))
        self.assertEqual(pair["control"]["timely"],2)
        self.assertEqual(pair["churn"]["cancelled"],{"prefill":1,"decode":1})
        self.assertEqual(pair["churn"]["timely_by_cache"],{"hit":1,"miss":1})
        self.assertEqual(pair["churn"]["queue_p95_ms"],.5)
        self.assertEqual(pair["churn"]["partial_prefill_tokens"],64)

    def test_deadlines_include_launch_delay_and_drain(self):
        r = fixture(0)
        row = r["rows"][1]
        row.update(sent=1.1,headers=1.2,first=1.3,end=1.35)
        r["native"][1].update(submitted=1.15,finished=1.34)
        r["elapsed"] = 2
        result = audit(r)
        self.assertEqual(result["timely"],1)
        self.assertEqual(result["timely_per_s"],.5)
        self.assertEqual(result["first_p95_ms"],800)
        self.assertEqual(result["launch_p95_ms"],600)

    def test_rejection_and_changed_answer_are_misses(self):
        r = fixture(0)
        r["rows"][0]["digest"] = "f"*64
        last = r["rows"][1]
        for key in ("digest","first","usage"):
            del last[key]
        last["status"] = 429
        r["native"].pop()
        result = audit(r)
        self.assertEqual(result["useful"],2)
        self.assertEqual(result["timely"],0)
        self.assertEqual(result["rejected"],{"keep":1})
        self.assertEqual(result["mismatches"],1)

    def test_missing_work_or_invalid_observations_fail(self):
        for update in (lambda r:r["rows"].pop(),lambda r:r["native"].pop(),
                       lambda r:r["native"][1].update(phase="decode"),
                       lambda r:r["native"][3].update(generated=1),
                       lambda r:r["native"][0].update(queue_ns=500000000),
                       lambda r:r["rows"][0].update(offset=.1),
                       lambda r:r["rows"][0].update(first=float("nan")),
                       lambda r:r["final"].update(resident=80),
                       lambda r:r["peak"].update(reserved=2128),
                       lambda r:r["rows"][0]["usage"]["prompt_tokens_details"].update(cached_tokens=0)):
            run = fixture(2)
            update(run)
            with self.assertRaises(ValueError):
                audit(run)

    def test_only_extra_arrivals_may_change(self):
        control = fixture(0)
        trial = fixture(2)
        for update in (lambda r:r["config"].update(active=1),
                       lambda r:r["refs"].reverse()):
            changed = copy.deepcopy(trial)
            update(changed)
            with self.assertRaises(ValueError):
                compare(control,changed)

    def test_counters_agree_with_native_trace(self):
        r = fixture(2)
        r["native"][3]["private"] = 14
        r["final"].update(cancelled_queued=0,cancelled_prefill=1,cancelled_decode=1,
                          cancelled_prompt_tokens=78,cancelled_generated_tokens=3)
        self.assertTrue(audit(r)["native_counters_checked"])
        for field in r["final"]:
            if field.startswith("cancelled_"):
                changed = copy.deepcopy(r)
                changed["final"][field] += 1
                with self.assertRaisesRegex(ValueError,"counters disagree"):
                    audit(changed)


class SolverTraffic(unittest.TestCase):
    def setUp(self):
        from experiments.solver_traffic import ORDER
        self.runs = {}
        for i,name in enumerate(ORDER):
            r = fixture(2)
            r["config"]["solver_threads"] = int(name[0])
            r["rows"][0]["sent"] = i*.001
            r["native"][3]["private"] = 14
            r["final"].update(cancelled_queued=0,cancelled_prefill=1,cancelled_decode=1,
                              cancelled_prompt_tokens=78,cancelled_generated_tokens=3)
            r["solver_load"] = (dict(traffic_end=1.1,child_end=2,solves=1,solve_seconds=1.9)
                                if name[0]!="0" else None)
            self.runs[name] = r

    def test_order_and_provenance(self):
        from experiments.solver_traffic import compare_trials
        self.assertEqual(len(compare_trials(self.runs)),6)
        for change in (lambda runs:runs.pop("1b"),
                       lambda runs:runs.update({"1b":runs["1a"]}),
                       lambda runs:runs["0a"].update(solver_load=runs["1a"]["solver_load"]),
                       lambda runs:runs["8b"]["solver_load"].update(solve_seconds=.1),
                       lambda runs:runs["8b"]["config"].update(solver_threads=1)):
            runs = copy.deepcopy(self.runs)
            change(runs)
            with self.assertRaises(ValueError):
                compare_trials(runs)
