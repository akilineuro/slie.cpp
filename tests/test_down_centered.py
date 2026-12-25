from repair_fixture import TokenFixture
from copy import deepcopy
from dataclasses import asdict,replace
from types import SimpleNamespace
import unittest

from experiments import down_centered as trial, down_assignment as assignment, down_margin as margin, down_divergence as divergence
from experiments import down_paths as paths, down_generated as generated
from experiments.audit_down_qualification import audit_alternative_paths, audit_centered, audit_assignment, audit_margin, audit_divergence
from experiments.down_centered import q,prior,paired
from slie_cpp.deployment import Deployment, Repair, _check_down_fit


class Centered(unittest.TestCase):
    def test_training_plan(self):
        older = q.TASKS+paired.TASKS
        bank = prior.prior.prior.prior
        for prev in (prior,prior.prior,prior.prior.prior,bank,bank.previous,
                     bank.mixed,bank.mixed.span,bank.mixed.previous):
            older += sum(prev.BANKS.values(),[])
        new = sum(list(assignment.BANKS.values())[1:],[])
        self.assertTrue(set(map(q.prompt,older+sum(trial.BANKS.values(),[]))).isdisjoint(map(q.prompt,new)))
        self.assertEqual(len(set(map(q.prompt,sum(assignment.BANKS.values(),[])))),66)
        fresh = sum(list(trial.BANKS.values())[1:],[])
        self.assertTrue(set(map(q.prompt,older)).isdisjoint(map(q.prompt,fresh)))
        self.assertEqual(len(set(map(q.prompt,sum(trial.BANKS.values(),[])))),66)
        self.assertEqual(len(trial.REPAIRS),14)
        self.assertEqual(len(trial.GUARDS),14)
        fresh_margin = sum(list(margin.BANKS.values())[1:],[])
        self.assertTrue(set(map(q.prompt,older+fresh+new)).isdisjoint(map(q.prompt,fresh_margin)))
        self.assertEqual(len(set(map(q.prompt,sum(margin.BANKS.values(),[])))),66)
        fresh_divergence = sum(list(divergence.BANKS.values())[1:],[])
        self.assertTrue(set(map(q.prompt,older+fresh+new+fresh_margin)).isdisjoint(map(q.prompt,fresh_divergence)))
        self.assertEqual(len(set(map(q.prompt,sum(divergence.BANKS.values(),[])))),66)
        fresh_paths = sum(list(paths.BANKS.values())[1:],[])
        older += fresh+new+fresh_margin+fresh_divergence
        self.assertTrue(set(map(q.prompt,older)).isdisjoint(map(q.prompt,fresh_paths)))
        self.assertEqual(len(set(map(q.prompt,sum(paths.BANKS.values(),[])))),66)
        fresh_generated = sum(list(generated.BANKS.values())[1:],[])
        self.assertTrue(set(map(q.prompt,older+fresh_paths)).isdisjoint(map(q.prompt,fresh_generated)))
        self.assertEqual(len(set(map(q.prompt,sum(generated.BANKS.values(),[])))),66)
        for triple in trial.TRIPLES+prior.TRIPLES+assignment.TRIPLES+margin.TRIPLES+divergence.TRIPLES+paths.TRIPLES+generated.TRIPLES:
            self.assertEqual(len(set(t[1:4] for t in triple)),1)
            self.assertEqual(len(set(t[4] for t in triple)),3)
            self.assertEqual([t[0] for t in triple],list("^&|"))
        ids = {}
        for t in trial.DEVELOPMENT:
            ids[q.prompt(t)] = (1,)
            ids[q.prompt(t)+" "+t[2]] = (1,2,3)
        a,b = trial.plan(ids,lambda *args:args)
        self.assertEqual(a[1:],b[1:])
        self.assertEqual(a[1],[(t,3,4,False) for t in trial.MATCHED])
        self.assertEqual(a[2],[(t,1,4,True) for t in trial.VERIFIED])

        for name,records,guards in assignment.plan(ids,lambda *args:args):
            self.assertIn(name,("plain","assignment"))
            self.assertEqual((records,guards),a[1:])

    def fixture(self,bank):
        good = {q.prompt(t):dict(raw=q.canonical(t).encode().hex(),tokens=2,nll=1.,losses=[.5,1.5],
                                predictions=[1,2],generated=[1,2],first_ms=1.)
                for t in sum(bank.BANKS.values(),[])}
        for i,t in enumerate(trial.OBSERVED):
            good[q.prompt(t)]["generated"] = [2]*(6+i%2)
        before = deepcopy(good)
        for t,raw in trial.BASELINE.items():
            before[q.prompt(t)]["raw"] = raw.hex()
        repeat = {q.prompt(t):deepcopy(before[q.prompt(t)]) for t in trial.DEVELOPMENT}
        pair = []
        for i in range(2):
            c = SimpleNamespace(scope=q.SCOPE,parent=q.BASE,digest=str(i+1)*64)
            groups,e = q.evidence(c,before,good,good,123,bank.BANKS,trial.REPAIRS,judge=q.semantic_hit)
            pair.append(dict(before=before,repeat=repeat,after=deepcopy(good),shadow=good,
                             results=groups,evidence=asdict(e),decision="rejected",scorer="bits-v2",
                             fit_seconds=1.,supervised=24,targets=24,protected=75,
                             compact=True,shared_scores=True,center_triples=bool(i)))
        return pair

    def test_alternative_paths(self):
        from experiments.collect_paths import REGRESSION
        self.assertEqual(len(paths.ALTERNATIVES),6)
        self.assertNotIn(REGRESSION,sum(paths.BANKS.values(),[]))
        for task in paths.ALTERNATIVES:
            answer = paths.expression(task)
            paths.verified_path(task,answer)
            for bad in (answer.rstrip(),answer.replace("^","&")," True\n"," a()\n"):
                with self.assertRaises(ValueError):
                    paths.verified_path(task,bad)
        for task in (REGRESSION,paths.TRIPLES[0][2]):
            with self.assertRaises(ValueError):
                paths.verified_path(task,paths.expression(task))

    def test_path_audit(self):
        pair = self.fixture(paths)
        for run,n in zip(pair,(75,121),strict=True):
            run.update(fixed_norm=True,training_threads=4,update_norm=.1,center_triples=False,
                       supervised=27,targets=27,protected=n)
        self.assertEqual(audit_alternative_paths(*pair)["paths"]["shadow_token_matches"],66)
        for change in (dict(training_threads=1),dict(targets=24),dict(supervised=24),
                       dict(fixed_norm=False),dict(protected=75),dict(update_norm=.101)):
            with self.assertRaises(ValueError):
                audit_alternative_paths(pair[0],{**pair[1],**change})

    def test_generated_audit(self):
        from experiments.audit_down_qualification import audit_generated
        pair = self.fixture(generated)
        for run in pair:
            run.update(fixed_norm=True,training_threads=4,update_norm=.1,center_triples=False,
                       supervised=27,targets=27,protected=121)
        self.assertEqual(audit_generated(*pair)["generated"]["shadow_token_matches"],66)
        for change in (dict(training_threads=1),dict(targets=26),dict(protected=75),
                       dict(fixed_norm=False),dict(protected=131),dict(update_norm=.102)):
            with self.assertRaises(ValueError):
                audit_generated(pair[0],{**pair[1],**change})

    def test_exclude_training_and_replay(self):
        record = Repair(q.SCOPE,1e10,2,tuple(range(9)),True,True,True,True,replay_only=True)
        # Exhaust every mask, including a skipped first decision and adjacent gaps.
        for mask in range(128):
            skip = {record.ids[:2+i] for i in range(7) if mask & (1<<i)}
            chunks = list(generated.uncovered(record,skip))
            self.assertEqual(generated.prefixes(chunks),generated.prefixes([record])-skip)
            self.assertEqual(sum(len(r.ids)-r.first for r in chunks),7-len(skip))
            for r in chunks:
                self.assertEqual(r,replace(record,ids=record.ids[:len(r.ids)],first=r.first))

    def test_generated_replay_coverage(self):
        from types import SimpleNamespace
        from experiments.analyze_paths import reached
        row = SimpleNamespace(first=3,ids=(1,2,3,4,5))
        self.assertEqual(reached([1,2],[3,4,5],row),2)
        self.assertEqual(reached([1,2],[3,7,5],row),1)
        self.assertEqual(reached([1,2],[7,4,5],row),0)
        self.assertEqual(reached([1,2],[3],row),0)
        with self.assertRaises(ValueError):
            reached([2,1],[3,4,5],row)

    def test_replay_drift(self):
        from experiments.analyze_paths import drift
        base = [[(1,1.),(3,2.)],[(4,.5)]]
        result = drift(base,[[(1,1.),(2,3.)],[(4,1.)]])
        self.assertEqual(result,dict(count=3,changed_winners=1,max_abs_loss_change=1.,mean_abs_loss_change=.5))
        for bad in ([],base[:-1],[base[0],[]],[base[0],base[0]]):
            with self.assertRaises(ValueError):
                drift(base,bad)

    def test_divergence_plan(self):
        a,_ = self.fixture(divergence)
        before,repeat = a["before"],a["repeat"]
        ids = {}
        for i,t in enumerate(trial.DEVELOPMENT):
            p = q.prompt(t)
            ids[p] = (i,)
            ids[p+" "+t[2]] = (i,2)
            ids[p+q.canonical(t)] = (i,2,3,4)
        for t in trial.REPAIRS:
            before[q.prompt(t)]["generated"] = [2,5]
            repeat[q.prompt(t)]["generated"] = [2,5]
            if (t[1],t[0]) in trial.NESTED_OUTPUTS:
                before[q.prompt(t)]["generated"] = [8,5]
                repeat[q.prompt(t)]["generated"] = [8,5]
        a,b = divergence.plan(ids,lambda *args:args,before,repeat)
        self.assertEqual(a[1],b[1][:24])
        self.assertEqual(a[2],b[2])
        self.assertEqual(len(b[1]),27)
        for t,start,end,replay in b[1][24:]:
            self.assertEqual((start,end,replay),(1,2,False))
            self.assertIn((t[1],t[0]),trial.NESTED_OUTPUTS)
        key = q.prompt(b[1][-1][0])
        repeat[key]["generated"] = [2,3]
        with self.assertRaises(ValueError):
            divergence.plan(ids,lambda *args:args,before,repeat)
        before[key]["generated"] = [2,3]
        with self.assertRaisesRegex(ValueError,"divergence count"):
            divergence.plan(ids,lambda *args:args,before,repeat)

    def test_divergence_audit(self):
        pair = self.fixture(divergence)
        for run,n in zip(pair,(24,27),strict=True):
            run.update(fixed_norm=True,training_threads=4,update_norm=.1,center_triples=False,
                       supervised=n,targets=n)
        self.assertEqual(audit_divergence(*pair)["divergence"]["shadow_token_matches"],66)
        for change in (dict(training_threads=1),dict(targets=24),dict(supervised=24),
                       dict(fixed_norm=False),dict(update_norm=.099)):
            with self.assertRaises(ValueError):
                audit_divergence(pair[0],{**pair[1],**change})

    def test_metal_replay(self):
        from experiments.analyze_divergence import compare_rows
        a,_ = self.fixture(divergence)
        base = a["before"]
        tasks = sum(divergence.BANKS.values(),[])
        other = deepcopy(base)
        key = q.prompt(tasks[0])
        other[key]["generated"] = [7]
        self.assertEqual(compare_rows(tasks,base,other)["matches"],65)
        for bad in ([],[True],[1.5],[-1],[1]*17):
            other[key]["generated"] = bad
            with self.assertRaises(ValueError):
                compare_rows(tasks,base,other)
        del other[key]
        with self.assertRaises(ValueError):
            compare_rows(tasks,base,other)

    def test_margin_audit(self):
        pair = self.fixture(margin)
        for data in pair:
            data.update(update_norm=.1,center_triples=False)
        report = audit_margin(*pair)
        self.assertEqual(report["margin"]["fresh_bits"]["count"],24)
        pair[1]["update_norm"] = .101
        with self.assertRaisesRegex(ValueError,"unmatched comparison"):
            audit_margin(*pair)

    def test_assignment_audit(self):
        pair = self.fixture(assignment)
        for data in pair:
            data.update(update_norm=.1,center_triples=False)
        report = audit_assignment(*pair)
        self.assertEqual(report["assignment"]["supervised_ops"]["wins"],14)
        for invalid in (.1001,float("nan"),True,None):
            pair[0]["update_norm"] = invalid
            with self.assertRaisesRegex(ValueError,"unmatched comparison"):
                audit_assignment(*pair)

    def test_audit(self):
        pair = self.fixture(trial)
        repeat = pair[0]["repeat"]
        report = audit_centered(*pair)
        self.assertEqual(report["centered"]["supervised_ops"]["wins"],14)
        self.assertEqual(report["centered"]["fresh_bits"]["count"],24)
        self.assertEqual(sum(row["witness"] is not None for row in report["witnesses"]["base"]["matched"]),14)
        self.assertTrue(all(x["status"]=="equivalent" for x in report["witnesses"]["centered"]["evaluation"]))
        for key,value in (("center_triples",1),("targets",23),("supervised",14),("protected",64)):
            altered = deepcopy(pair)
            altered[1][key] = value
            with self.assertRaises(ValueError):
                audit_centered(*altered)
        repeat[q.prompt(trial.MATCHED[0])]["raw"] = "00"
        with self.assertRaisesRegex(ValueError,"unverified matched"):
            audit_centered(*pair)

    def test_controller(self):
        d = Deployment(TokenFixture(),"test",mode="manual")
        r = Repair("test",1e10,1,(1,4),True,True,True,True)
        keep = d.collect(replace(r,ids=(8,9),replay_only=True))
        keys = [d.collect(replace(r,ids=ids)) for ids in ((1,4),(2,4),(3,5),(4,5,6))]
        def fit(records,**kw):
            d.fit_final_down("unused","unused","unused",records,requested=True,replay_keys=[keep],**kw)
        for records in (keys[:2],keys[:3],keys[1:]):
            with self.assertRaisesRegex(ValueError,"distinct single-token"):
                fit(records,center_triples=True)
        for options in (dict(fixed_norm=True,parent="unused"),dict(fixed_norm=1),
                        dict(fixed_norm=True,center_triples=True),dict(fixed_norm=True,match_triples="margin"),
                        dict(match_triples="fixed"),dict(match_triples="assignment",parent="unused"),
                        dict(match_triples="assignment",center_triples=True),dict(match_triples="bad"),
                        dict(match_triples="plain"),dict(match_triples="assignment")):
            with self.assertRaises(ValueError):
                fit(keys[:3],**options)
        with self.assertRaises(ValueError):
            fit(keys,center_triples=1)
        with self.assertRaises(ValueError):
            fit(keys,center_triples=True,parent="unused")

    def test_fit_report(self):
        report = dict(targets="3",protected_rows="2",steps="1",max_drift="1e-8",
                      training_nll="0.6",initial_nll="2",rank="4",centered_triples="1",objective="0.8")
        _check_down_fit(report,3,2,center_triples=True)
        for key in ("objective","centered_triples","training_nll","initial_nll"):
            with self.assertRaises(RuntimeError):
                _check_down_fit({k:v for k,v in report.items() if k!=key},3,2,center_triples=True)
        for extra in (dict(centered_triples="2"),dict(objective="0.5"),dict(objective="nan"),dict(objective="2")):
            with self.assertRaises(RuntimeError):
                _check_down_fit({**report,**extra},3,2,center_triples=True)

    def test_fixed_report(self):
        r = dict(targets="2",protected_rows="2",steps="2",max_drift="1e-8",rank="4",
                 training_nll="0.6",initial_nll="2",matched_mode="fixed",update_norm="0.1",
                 initial_objective="2",objective="0.6")
        _check_down_fit(r,2,2,match_triples="fixed")
        for change in (dict(initial_objective="2.01"),dict(objective=".7"),
                       dict(matched_mode="plain"),dict(update_norm="inf")):
            with self.assertRaises(RuntimeError):
                _check_down_fit({**r,**change},2,2,match_triples="fixed")

    def test_first_line_token_validation(self):
        from experiments.token_traces import validate_answer
        pieces = {1:(False,b" x"),2:(False,b"\n\n"),3:(True,b"<end>")}
        def check(tokens,raw):
            validate_answer({"raw":raw.hex(),"generated":tokens},pieces)
        check([1,2],b" x\n\n")
        check([1,3],b" x")
        check([1]*16,b" x"*16)
        for tokens,raw in (([1],b" x"),([1,2,3],b" x\n\n"),([1,2],b" y\n\n"),
                           ([1,3,2],b" x\n\n"),([1,3],b" x<end>"),([1,4],b" x"),
                           ([True,2],b" x\n\n"),([1]*17,b" x"*17)):
            with self.assertRaises(ValueError):
                check(tokens,raw)

    def test_assignment_report(self):
        report = dict(targets="3",protected_rows="2",steps="2",max_drift="1e-8",rank="4",
                      training_nll="0.6",initial_nll="2",matched_mode="assignment",update_norm="0.1",
                      initial_objective="2.6",objective="0.9")
        _check_down_fit(report,3,2,match_triples="assignment")
        _check_down_fit(dict(report,matched_mode="margin"),3,2,match_triples="margin")
        with self.assertRaises(RuntimeError):
            _check_down_fit(report,3,2,match_triples="margin")
        for change in (dict(update_norm="nan"),dict(update_norm=".1001"),dict(matched_mode="plain"),
                       dict(objective="0.59"),dict(initial_objective="1.9"),dict(objective="2.6")):
            with self.assertRaises(RuntimeError):
                _check_down_fit({**report,**change},3,2,match_triples="assignment")

    def test_dense_reconstruction(self):
        import struct
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test"
            header = struct.pack("<8sIIIf",b"SLIEFFN1",4,4,4,4.)+bytes(96)
            identity = [float(i%5==0) for i in range(16)]
            path.write_bytes(header+struct.pack("<32f",*identity,*[x*.05 for x in identity])+bytes(32))
            self.assertAlmostEqual(assignment.measure_norm(path),.1)
            path.write_bytes(header+struct.pack("<32f",*identity,*identity)+bytes(32))
            with self.assertRaisesRegex(ValueError,"update size"):
                assignment.measure_norm(path)
