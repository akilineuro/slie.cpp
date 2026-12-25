from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_native_budget import normalize, position_counts


def fixture():
    worker = dict(active=0,queued=0,resident=0,reserved=0,quality_pending=False,
                  worker_quality_eligible=2,worker_quality_diverted=1,processed=100)
    baseline = dict(version="v",quality_pending=False,quality_failed=0,rollbacks=0,
                    quality_budget_used=0,quality_passed=8,quality_eligible=4,quality_diverted=2,
                    workers=[deepcopy(worker),deepcopy(worker)])
    previous = deepcopy(baseline)
    previous["quality_passed"] -= 2
    for w in previous["workers"]:
        w["processed"] -= 10
    final = deepcopy(baseline)
    final.update(quality_passed=10,quality_eligible=6,quality_diverted=4)
    for w in final["workers"]:
        w.update(worker_quality_eligible=3,worker_quality_diverted=2,processed=111)
    # Five prompt positions, then three with one decoder, then two decode rows.
    data = dict(baseline=baseline,stats=final,budget=3,
                clients=[dict(worker=j,step=0,name="public",times=[1,2,3]) for j in range(2)],
                samples=[[dict(probes=[]),dict(probes=[[1,0,True]]),dict(probes=[[1,0,False]])]
                         for _ in range(2)],
                rounds=[dict(ms=i+1,processed=[n,n],passes=8 if i<2 else 10,diverted=4)
                        for i,n in enumerate([105,109,111])])
    return data,previous


class BudgetAudit(unittest.TestCase):
    def test_native_accounting(self):
        data,prev = fixture()
        fresh = normalize(data,prev,"v")
        self.assertEqual(data["stats"]["quality_passed"],10)
        self.assertEqual(fresh["stats"]["quality_passed"],4)
        self.assertEqual(fresh["rounds"][0]["diverted"],2)
        self.assertEqual(fresh["stats"]["workers"][0]["worker_quality_eligible"],1)
        self.assertEqual(position_counts(fresh,{"public":5},[3]),
                         [dict(prompts=8,mixed_ticks=1,peak=3,at_cap=1)]*2)
        fresh["budget"] = 0
        self.assertEqual(position_counts(fresh,{"public":5},[3])[0]["at_cap"],0)

    def test_bad_positions(self):
        data,prev = fixture()
        fresh = normalize(data,prev,"v")
        for index,count in [(0,104),(1,108),(1,110),(2,112),(0,165)]:
            with self.subTest(index=index,count=count),self.assertRaises(ValueError):
                changed = deepcopy(fresh)
                changed["rounds"][index]["processed"][1] = count
                position_counts(changed,{"public":5},[3])
        with self.assertRaisesRegex(ValueError,"prompt completion"):
            position_counts(fresh,{"public":5},[2])

    def test_must_reverify_and_drain(self):
        for key,value in [("quality_passed",6),("quality_budget_used",1),
                          ("quality_eligible",5),("version","other")]:
            data,prev = fixture()
            data["baseline"][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                normalize(data,prev,"v")
        for key,value in [("worker_quality_eligible",1),("active",1),("processed",90)]:
            data,prev = fixture()
            data["baseline"]["workers"][0][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                normalize(data,prev,"v")
