import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_replica_window import replay


def fixture():
    # One replica passes in round zero. The other finishes in round one.
    # The first worker to submit in round two receives the renewed allowance.
    orders = [[("test","a")]*3,[("test","b")]*3]
    traces = {"test":{v:{"traces":{name:[[k,"0a",None]] for name in "ab"}}
                      for v,k in (("base",1),("scoped",2))}}
    rows = []
    for i in range(3):
        for j in (i%2,1-i%2):
            active = i!=1 and j==0
            rows.append(dict(i=i,worker=j,name="ab"[j],bank="test",step=i,version=active,
                             began=i+.1,times=[i+1],trace=[[2 if active else 1,"0a","length"]]))
    rounds = [dict(ms=i+1,passes=p,used=u,diverted=d,pending=p%2==1)
              for i,(p,u,d) in enumerate([(3,1,1),(4,0,3),(6,0,4)])]
    worker = dict(active=0,queued=0,reserved=0,resident=0,quality_pending=False)
    stats = dict(quality_passed=6,quality_budget_used=0,quality_diverted=4,quality_failed=0,
                 quality_pending=False,rollbacks=0,workers=[worker,worker.copy()])
    return dict(clients=rows,rounds=rounds,stats=stats),orders,traces


class ReplicaWindowAudit(unittest.TestCase):
    def test_renewal_requires_both_workers(self):
        data,orders,traces = fixture()
        self.assertEqual(len(replay(data,orders,traces,1,1)),6)
        for path,value in [
            (("clients",1,"version"),True), (("clients",2,"worker"),0),
            (("clients",3,"version"),True), (("clients",4,"trace",0,0),1),
            (("clients",5,"times",0),3.5), (("clients",0,"began"),float("nan")),
            (("rounds",0,"used"),0), (("rounds",0,"pending"),False),
            (("rounds",1,"passes"),2), (("rounds",2,"diverted"),1),
            (("stats","workers",1,"resident"),1), (("stats","quality_failed"),1),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                edited = copy.deepcopy(data)
                obj = edited
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                replay(edited,orders,traces,1,1)

    def test_unlimited_with_control(self):
        data,orders,traces = fixture()
        traces["test_controls"] = traces["test"]
        for row in data["clients"]:
            if row["worker"]:
                row["bank"] = "test_controls"
                orders[1][row["i"]] = ("test_controls","b")
            else:
                row.update(version=True,trace=[[2,"0a","length"]])
        for step in data["rounds"]:
            step.update(used=0,diverted=0)
        data["stats"]["quality_diverted"] = 0
        self.assertEqual(len(replay(data,orders,traces,None,1)),6)
        data["clients"][1]["version"] = True
        with self.assertRaisesRegex(ValueError,"version"):
            replay(data,orders,traces,None,1)

    def test_distinguish_trace_changes_from_correctness(self):
        from experiments.audit_replica_window import paired_answers
        rows = [dict(bank="bank",name=name,worker=worker,version=worker==0,
                     trace=token) for name,pair in (("a",(1,2)),("b",(1,3)),("c",(1,1)))
                for worker,token in enumerate(pair)]
        def compare():
            return paired_answers(rows,lambda r:r["trace"]!=3)
        self.assertEqual(compare(),dict(prompts=3,split_version=3,changed_trace=2,
                                        different_correctness=1))
        rows[1]["version"] = True
        with self.assertRaisesRegex(ValueError,"disagreement"):
            compare()
        rows[1]["version"] = False
        rows.pop()
        with self.assertRaisesRegex(ValueError,"missing"):
            compare()
        rows.append(rows[0])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            compare()

    def test_window_ends_on_last_replica(self):
        from experiments.audit_replica_window import windows
        data,_,_ = fixture()
        self.assertEqual(windows(data["rounds"],1),[dict(ticks=2,ms=2)])
        with self.assertRaisesRegex(ValueError,"unfinished"):
            windows(data["rounds"][:1],1)

    def test_local_diversion_metrics(self):
        data,orders,traces = fixture()
        stats = data["stats"]
        stats["quality_eligible"] = 6
        for j,w in enumerate(stats["workers"]):
            w.update(worker_quality_eligible=3,worker_quality_diverted=1+2*j)
        replay(data,orders,traces,1,1)
        stats["quality_eligible"] = 5
        with self.assertRaisesRegex(ValueError,"deployment"):
            replay(data,orders,traces,1,1)
        stats["workers"][1]["worker_quality_diverted"] = 1
        with self.assertRaisesRegex(ValueError,"worker"):
            replay(data,orders,traces,1,1)

    def test_comparison_rejects_mismatched_batches(self):
        from unittest.mock import patch
        from experiments.audit_replica_window import compare
        from experiments.replica_window import COUNT
        serial = dict(limit=COUNT)
        for second in [dict(limit=None,batch=3),dict(limit=COUNT,batch=1),
                       dict(limit=COUNT,batch=65),dict(limit=COUNT,batch=3,width=5)]:
            with self.subTest(second=second), patch("experiments.audit_replica_window.read",
                    side_effect=[serial.copy(),second]),self.assertRaisesRegex(ValueError,"batch settings"):
                compare(["first","second"],batches=True)

    def test_rollback_is_not_a_completed_measurement(self):
        from experiments.audit_replica_window import latency_failure
        base = "0"*64
        digest = "e"*64
        data = dict(stats=dict(version=base,rollbacks=1,quality_failed=0,quality_pending=False,
                              quality_passed=2,quality_eligible=13,quality_diverted=1,
                              workers=[dict(quality_pending=False)]*2),
                    audit=[[0,0,"auto","promote",digest],[1,1,"auto","first-token-latency",base]],
                    rounds=[dict(pending=True,used=12,ms=100)],step=1,admitted=20,ms=2300)
        result = latency_failure(data,12,digest)
        self.assertEqual(result["outcome"],"first-token-latency")
        self.assertNotIn("served_correct",result)
        for key,value in (("rollbacks",0),("quality_pending",True),("quality_failed",1)):
            altered = copy.deepcopy(data)
            altered["stats"][key] = value
            with self.assertRaises(ValueError):
                latency_failure(altered,12,digest)
        data["audit"][-1][3] = "quality-mismatch"
        with self.assertRaises(ValueError):
            latency_failure(data,12,digest)

    def test_dispatch_coverage(self):
        from experiments.audit_replica_window import check_dispatch
        data,_,_ = fixture()
        sample = [dict(waiting=1,probes=[[1,0,True]]),
                  dict(waiting=1,probes=[[1,0,False]]),
                  dict(waiting=1,probes=[[2,0,True]])]
        data["samples"] = [sample,copy.deepcopy(sample)]
        self.assertEqual(check_dispatch(data,2,1,1),[dict(running=1,prefill=1,probes=2)]*2)
        for i,change in [(0,dict(waiting=2)),(0,dict(probes=[[1,0,False]])),
                         (1,dict(probes=[[1,0,True],[2,0,True]])),
                         (2,dict(probes=[])),(2,dict(probes=[[2,1,True]]))]:
            broken = copy.deepcopy(data)
            broken["samples"][1][i].update(change)
            with self.assertRaises(ValueError):
                check_dispatch(broken,2,1,1)

    def test_dispatch_budget_uses_current_waiters(self):
        from experiments.audit_replica_window import check_dispatch
        data,_,_ = fixture()
        data["stats"]["quality_passed"] = 4
        samples = [dict(waiting=1,probes=[[1,0,True]]),
                   dict(waiting=1,probes=[[1,0,False],[2,1,True]]),
                   dict(waiting=1,probes=[[2,1,False]])]
        data["samples"] = [samples,copy.deepcopy(samples)]
        check_dispatch(data,2,2,2,True)
        samples[0]["probes"].append([2,1,True])
        with self.assertRaisesRegex(ValueError,"ignored waiting"):
            check_dispatch(data,2,2,2,True)
        check_dispatch(data,2,2,2,False)

    def test_check_pacing_uses_first_and_last_client_events(self):
        from experiments.audit_replica_window import check_dispatch
        data,_,_ = fixture()
        data["stats"]["quality_passed"] = 4
        for row in data["clients"]:
            if row["step"]==0:
                row["times"] = [1,2,3]
        samples = [dict(waiting=1,probes=[[1,0,True]]),
                   dict(waiting=1,probes=[[1,0,False]]),
                   dict(waiting=1,probes=[[2,1,True]])]
        data["samples"] = [samples,copy.deepcopy(samples)]
        self.assertEqual(check_dispatch(data,2,3,2,True,2)[0]["streaming_starts"],1)
        with self.assertRaisesRegex(ValueError,"not paced"):
            check_dispatch(data,2,3,2,True,3)
        samples[1]["probes"].append([2,1,True])
        with self.assertRaisesRegex(ValueError,"not paced"):
            check_dispatch(data,2,3,2,True,2)

    def test_latency_pairs_require_same_route_across_all_arms(self):
        from experiments.audit_replica_window import matched_clients
        rows = [dict(worker=0,i=i,name=str(i),bank="bank",version=True,
                     trace=[[1,"0a","length"]],times=[10,20],began=0) for i in range(3)]
        a,b = copy.deepcopy(rows),copy.deepcopy(rows)
        a[0].update(version=False,trace=[])
        b[1].update(version=False,trace=[])
        b[2]["times"][-1] = 17
        reports = matched_clients([rows,a,list(reversed(b))])
        self.assertEqual(reports[2]["matched"],1)
        self.assertEqual(reports[2]["faster"],1)
        self.assertEqual(reports[2]["median_change_ms"],-3)
        b[2]["trace"] = []
        with self.assertRaisesRegex(ValueError,"answer changed"):
            matched_clients([rows,b])
        with self.assertRaisesRegex(ValueError,"client correspondence"):
            matched_clients([rows,a[:-1]])
