from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
import unittest

from experiments import down_mixed as trial
from experiments.audit_down_qualification import audit_mixed
from experiments.check_mixed_path import parse_details
from experiments.down_mixed import q, paired, NESTED, NESTED_IDS
from slie_cpp.deployment import _down_payload


class MixedReplay(unittest.TestCase):
    def setUp(self):
        self.p = q.prompt(NESTED)
        self.tasks = sum(trial.BANKS.values(),[])
        self.before = {q.prompt(t):dict(raw=q.canonical(t).encode().hex(),tokens=4,nll=1.,
                                         first_ms=10.,generated=[1,2]) for t in self.tasks}
        for t,raw in zip(trial.REPAIRS,trial.span.ERRORS,strict=True):
            self.before[q.prompt(t)]["raw"] = raw.hex()
        raw = b" (red_bits & green_bits) | (green_bits & red_bits)\n\n"
        self.before[self.p].update(raw=raw.hex(),generated=NESTED_IDS.copy())
        self.repeat = {q.prompt(t):deepcopy(self.before[q.prompt(t)]) for t in trial.DEVELOPMENT}

    def test_fresh_banks(self):
        prior = q.TASKS+paired.TASKS+sum(trial.span.BANKS.values(),[])+sum(trial.previous.BANKS.values(),[])
        fresh = trial.PRIMARY+trial.CONFIRM+trial.RETENTION
        self.assertTrue(set(map(q.prompt,prior)).isdisjoint(map(q.prompt,fresh)))
        self.assertEqual(len(set(map(q.prompt,self.tasks))),25)
        self.assertIn(NESTED,trial.BANKS["training"])

    def test_original_prefixes_include_last_decision(self):
        trial.verify(self.before,self.repeat)
        self.assertTrue(q.semantic_hit(NESTED,self.before[self.p]))
        self.assertFalse(q.hit(NESTED,self.before[self.p]))
        guard = paired.observed_guard(NESTED,{self.p:(8,9)},self.before,self.repeat,1e10)
        self.assertEqual(guard.ids,(8,9,*NESTED_IDS))
        self.assertTrue(guard.replay_only)
        repair = q.Repair(q.SCOPE,1e10,1,(1,2),True,True,True,True)
        line = _down_payload([repair],[guard]).splitlines()[0]
        self.assertEqual(line.decode(),"keep 2 8 9 "+" ".join(map(str,NESTED_IDS[:-1])))

    def test_inconsistent_or_wrong_trace(self):
        for field,value in (("generated",[1]),("raw","00")):
            repeated = deepcopy(self.repeat)
            repeated[self.p][field] = value
            with self.assertRaises(ValueError):
                paired.observed_guard(NESTED,{self.p:(1,)},self.before,repeated,1e10)
        self.before[self.p]["raw"] = b" red_bits | green_bits\n".hex()
        with self.assertRaises(ValueError):
            paired.observed_guard(NESTED,{self.p:(1,)},self.before,self.before,1e10)

    def test_audit_flags_nested_loss(self):
        pair = []
        for i,count in enumerate([10,25]):
            candidate = SimpleNamespace(scope=q.SCOPE,parent=q.BASE,digest=str(i+1)*64)
            after = deepcopy(self.before)
            if not i:
                after[self.p].update(raw=b" red_bits | green_bits\n".hex(),generated=[4])
            groups,e = q.evidence(candidate,self.before,after,after,1000,trial.BANKS,trial.REPAIRS,
                                  judge=q.semantic_hit)
            pair.append(dict(before=self.before,repeat=self.repeat,after=after,shadow=after,
                             results=groups,evidence=asdict(e),decision="rejected",scorer="bits-v2",
                             fit_seconds=2.,supervised=4,protected=count,compact=True))
        report = audit_mixed(*pair)
        self.assertFalse(report["simple"]["nested"]["correct"])
        self.assertTrue(report["mixed"]["nested"]["same_tokens"])
        self.assertEqual(report["mixed_vs_simple"]["training"]["wins"],1)
        pair[1]["protected"] = 10
        with self.assertRaises(ValueError):
            audit_mixed(*pair)

    def test_score_details(self):
        output = ("position\ttarget\tpredicted\tnll\n3\t1\t1\t0.5\n4\t2\t1\t1.5\n"
                  "targets\t2\ncorrect\t1\nmean_nll\t1\nperplexity\t2.718\n")
        self.assertEqual(parse_details(output,3,[1,2]),[(1,.5),(1,1.5)])
        for change in (output.replace("0.5","nan"), output.replace("1.5","1.6"),
                       output.replace("4\t2","4\t3"),output.split("targets")[0]):
            with self.assertRaises(ValueError):
                parse_details(change,3,[1,2])
