from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import unittest

from experiments import down_union as trial
from experiments.audit_down_qualification import audit_union
from experiments.check_union_scores import split
from experiments.down_union import paired, q, mixed


class UnionTrial(unittest.TestCase):
    def setUp(self):
        self.tasks = sum(trial.BANKS.values(),[])
        good = {q.prompt(t):dict(raw=q.canonical(t).encode().hex(),tokens=5,nll=1.,
                                generated=[2,3],first_ms=1.) for t in self.tasks}
        good[q.prompt(mixed.NESTED)].update(
            raw=b" (red_bits & green_bits) | (green_bits & red_bits)\n\n".hex(),generated=mixed.NESTED_IDS.copy())
        for i,t in enumerate(trial.UNIONS):
            raw = b" (arrivals | departures)\n\n" if i==0 else (q.canonical(t)+"\n").encode()
            good[q.prompt(t)].update(raw=raw.hex(),generated=trial.UNION_IDS[i].copy())
        self.good = good
        self.before = deepcopy(good)
        for t,raw in zip(mixed.REPAIRS,mixed.span.ERRORS,strict=True):
            self.before[q.prompt(t)]["raw"] = raw.hex()
        for t,op in zip(trial.previous.OPERATORS,"&&&|",strict=True):
            self.before[q.prompt(t)]["raw"] = q.canonical(t).replace("^",op).encode().hex()
        self.repeat = {q.prompt(t):deepcopy(self.before[q.prompt(t)]) for t in trial.DEVELOPMENT}

    def test_fresh_and_matched(self):
        prior = q.TASKS+paired.TASKS
        for old in (mixed.span,mixed.previous,mixed,trial.previous):
            prior += sum(old.BANKS.values(),[])
        fresh = trial.PRIMARY+trial.CONFIRM+trial.BANKS["retention"]
        self.assertTrue(set(map(q.prompt,prior)).isdisjoint(map(q.prompt,fresh)))
        self.assertEqual(len(set(map(q.prompt,self.tasks))),45)
        for x,a,o in zip(trial.PRIMARY[:3]+trial.CONFIRM[:3],trial.INTERSECTIONS,trial.OR_CONTROLS,strict=True):
            self.assertEqual(x[2:4],a[2:4])
            self.assertEqual(x[2:4],o[2:4])
            self.assertEqual((x[0],a[0],o[0]),("^","&","|"))

    def test_protection_does_not_mix_conditions(self):
        trial.verify(self.before,self.repeat)
        ids = {q.prompt(t):(1,) for t in self.tasks}
        jobs = [("first",[],[]),("second",[],[])]
        def attach(other):
            return paired.attach_paths(jobs,trial.BANKS,ids,self.before,self.repeat,1e10,[mixed.NESTED],other)
        first,second = attach([mixed.NESTED]+trial.UNIONS)
        self.assertEqual(first[2],second[2][:1])
        self.assertEqual([len(r.ids)-r.first for r in second[2]],[15,7,4,4,4])
        self.assertEqual(jobs[1][2],[])
        for tasks in ([trial.PRIMARY[0]],trial.UNIONS*2):
            with self.assertRaises(ValueError):
                attach(tasks)
        self.repeat[q.prompt(trial.UNIONS[0])]["generated"][0] += 1
        with self.assertRaises(ValueError):
            trial.verify(self.before,self.repeat)

    def test_audit_counts_competing_controls(self):
        pair = []
        for i,count in enumerate((25,44)):
            c = SimpleNamespace(scope=q.SCOPE,parent=q.BASE,digest=str(i+1)*64)
            after = deepcopy(self.good)
            if i==0:
                for task in (trial.UNIONS[0],trial.OR_CONTROLS[0]):
                    after[q.prompt(task)].update(raw=q.canonical(task).replace("|","^").encode().hex(),
                                                 generated=[3])
            groups,e = q.evidence(c,self.before,after,after,123,trial.BANKS,trial.REPAIRS,judge=q.semantic_hit)
            pair.append(dict(before=self.before,repeat=self.repeat,after=after,shadow=after,
                             results=groups,evidence=asdict(e),decision="rejected",scorer="bits-v2",
                             fit_seconds=1.,supervised=8,targets=14,protected=count,compact=True))
        report = audit_union(*pair)
        self.assertEqual(len(report["correct_triplets"]["and_only"]),5)
        self.assertEqual(len(report["correct_triplets"]["and_or"]),6)
        self.assertEqual(report["and_only"]["or_development"]["losses"],1)
        self.assertEqual(report["and_only"]["or_controls"]["losses"],1)
        self.assertEqual(len(report["and_or"]["preserved_or_paths"]),4)
        pair[1]["protected"] = 25
        with self.assertRaises(ValueError):
            audit_union(*pair)

    def test_comparison_rows(self):
        body = "row\tadapter\tposition\ttarget\tpredicted\tnll\n0\tbase\t1\t3\t5\t1.5\n0\ta\t1\t3\t3\t0.2\n"
        def read(text):
            return split(text,["base","a"],[1],[(2,3)])
        self.assertEqual(read(body)["a"],[[(3,.2)]])
        for bad in (body.replace("base","a"),body.replace("base","unknown"),body.replace("0.2","nan"),
                    body.replace("1\t3","2\t3"),body.split("0\ta")[0]):
            with self.assertRaises(ValueError):
                read(bad)
