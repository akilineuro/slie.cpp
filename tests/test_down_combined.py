from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import unittest

from experiments import down_combined as trial
from experiments.audit_down_qualification import audit_combined
from experiments.check_combined_decisions import parse
from experiments.down_combined import mixed, q


class CombinedTrial(unittest.TestCase):
    def setUp(self):
        self.tasks = sum(trial.BANKS.values(),[])
        self.good = {q.prompt(t):dict(raw=q.canonical(t).encode().hex(),tokens=4,nll=1.,
                                      first_ms=10.,generated=[1,2]) for t in self.tasks}
        self.good[q.prompt(mixed.NESTED)].update(
            raw=b" (red_bits & green_bits) | (green_bits & red_bits)\n\n".hex(),generated=mixed.NESTED_IDS.copy())
        self.before = deepcopy(self.good)
        for t,raw in zip(mixed.REPAIRS,mixed.span.ERRORS,strict=True):
            self.before[q.prompt(t)]["raw"] = raw.hex()
        for t,op in zip(trial.OPERATORS,"&&&|",strict=True):
            self.before[q.prompt(t)]["raw"] = q.canonical(t).replace("^",op).encode().hex()
        self.repeat = {q.prompt(t):deepcopy(self.before[q.prompt(t)]) for t in trial.DEVELOPMENT}

    def test_fresh_evaluation(self):
        prior = q.TASKS+trial.paired.TASKS
        for old in (mixed.span,mixed.previous,mixed):
            prior += sum(old.BANKS.values(),[])
        fresh = trial.PRIMARY+trial.CONFIRM+trial.RETENTION
        self.assertTrue(set(map(q.prompt,prior)).isdisjoint(map(q.prompt,fresh)))
        self.assertEqual(len(set(map(q.prompt,self.tasks))),37)
        self.assertEqual(list(map(len,trial.BANKS.values())),[13,6,6,12])

    def test_same_guards_and_extra_targets(self):
        ids = {}
        for t in self.tasks:
            ids[q.prompt(t)] = (1,)
            ids[q.prompt(t)+" "+t[2]] = (1,2,3)
        a,b = trial.plan(ids,lambda *args:args)
        self.assertEqual(a[2],b[2])
        self.assertEqual(a[1],b[1][:4])
        self.assertEqual(b[1][4:],[(t,3,4,False) for t in trial.OPERATORS])

    def test_require_repeated_exact_mistake(self):
        trial.verify(self.before,self.repeat)
        for task in trial.OPERATORS:
            p = q.prompt(task)
            bad = deepcopy(self.before)
            bad[p]["raw"] = self.good[p]["raw"]
            with self.assertRaises(ValueError):
                trial.verify(bad,bad)
            bad = deepcopy(self.repeat)
            bad[p]["generated"] = [4]
            with self.assertRaises(ValueError):
                trial.verify(self.before,bad)

    def test_count_actual_supervised_repairs(self):
        pair = []
        for count in (4,8):
            candidate = SimpleNamespace(scope=q.SCOPE,parent=q.BASE,digest=str(count)*64)
            results,e = q.evidence(candidate,self.before,self.good,self.good,1000,trial.BANKS,
                                   trial.REPAIRS[:count],judge=q.semantic_hit)
            self.assertEqual(e.repaired_cases,count)
            pair.append(dict(before=self.before,repeat=self.repeat,after=self.good,shadow=self.good,
                             results=results,evidence=asdict(e),decision="rejected",scorer="bits-v2",
                             fit_seconds=2.,supervised=count,protected=25,compact=True,targets=count+6))
        report = audit_combined(*pair)
        self.assertTrue(report["combined"]["nested"]["same_tokens"])
        self.assertEqual(report["expressions"]["operators"]["wins"],4)
        for field in ("protected","targets","supervised"):
            bad = deepcopy(pair)
            bad[1][field] -= 1
            with self.assertRaises(ValueError):
                audit_combined(*bad)

    def test_detail_parser(self):
        text = "row\tposition\ttarget\tpredicted\tnll\n0\t1\t3\t5\t1.25\n1\t2\t4\t4\t0.25\n"
        def read(body):
            return parse(body,[1,2],[(0,3),(9,8,4)])
        self.assertEqual(read(text),[[(5,1.25)],[(4,0.25)]])
        for bad in ("",text+"\n",text.replace("1.25","nan"),text.replace("1.25","-1"),
                    text.replace("1\t2","0\t2"),text.replace("3\t5","4\t5"),text.rsplit("1\t2",1)[0]):
            with self.assertRaises(ValueError):
                read(bad)
