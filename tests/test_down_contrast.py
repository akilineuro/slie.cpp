from copy import deepcopy
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from experiments import down_contrast as trial
from experiments.audit_down_qualification import audit_contrast, audit_balanced, audit_alternative
from experiments import down_balanced as joint, down_alternative as alt
from experiments.check_contrast_branches import read_output
from experiments.down_contrast import q,prior,paired
from experiments.down_scores import compare


class Contrast(unittest.TestCase):
    def test_prompt_isolation(self):
        older = q.TASKS+paired.TASKS
        for bank in (prior,prior.previous,prior.mixed,prior.mixed.span,prior.mixed.previous):
            older += sum(bank.BANKS.values(),[])
        fresh = trial.PRIMARY+trial.CONFIRM+trial.BANKS["retention"]
        self.assertTrue(set(map(q.prompt,older)).isdisjoint(map(q.prompt,fresh)))
        self.assertEqual(len(set(map(q.prompt,sum(trial.BANKS.values(),[])))),51)
        for triple in trial.TRIPLES:
            self.assertEqual(len(set(t[1:4] for t in triple)),1)
            self.assertEqual(len(set(t[4] for t in triple)),3)
            self.assertEqual([t[0] for t in triple],list("^&|"))

    def test_budget(self):
        ids = {}
        for t in trial.DEVELOPMENT:
            ids[q.prompt(t)] = (1,)
            ids[q.prompt(t)+" "+t[2]] = (1,2)
        a,b = trial.plan(ids,lambda *args:args)
        self.assertEqual(a[1],b[1][:8])
        self.assertEqual(b[1][8:],[(t,2,3,False) for t in trial.EXTRA])
        self.assertEqual(a[2],b[2])

    def test_joint_plan(self):
        older = q.TASKS+paired.TASKS
        for bank in (trial,prior,prior.previous,prior.mixed,prior.mixed.span,prior.mixed.previous):
            older += sum(bank.BANKS.values(),[])
        fresh = sum(list(joint.BANKS.values())[1:],[])
        self.assertTrue(set(map(q.prompt,older)).isdisjoint(map(q.prompt,fresh)))
        self.assertEqual(len(set(map(q.prompt,sum(joint.BANKS.values(),[])))),57)
        for triple in joint.TRIPLES:
            self.assertEqual(len(set(t[1:4] for t in triple)),1)
            self.assertEqual(len(set(t[4] for t in triple)),3)
            self.assertEqual([t[0] for t in triple],list("^&|"))
        ids = {}
        for t in joint.DEVELOPMENT:
            ids[q.prompt(t)] = (1,)
            ids[q.prompt(t)+" "+t[2]] = (1,2,3)
        a,b = joint.plan(ids,lambda *args:args)
        self.assertEqual(a[1],b[1][:10])
        self.assertEqual(a[2],b[2])
        self.assertEqual(b[1][10:],[(t,3 if i<2 else 1,4,False) for i,t in enumerate(joint.EXTRA)])
        self.assertEqual([t[0] for t in joint.EXTRA],list("&&&|||"))

    def test_joint_audit(self):
        pair = self.fixture(joint,[(10,16,64),(16,30,64)])
        with self.assertRaisesRegex(ValueError,"reference changed"):
            audit_balanced(*pair)
        pair[0]["evidence"]["digest"] = "77d01c3c1513c5539bded6b1d737ed56021b25addf0374d03e1287b81f5a1b16"
        result = audit_balanced(*pair)
        self.assertEqual(result["balanced"]["new_repairs"]["wins"],6)
        self.assertEqual(len(result["correct_triplets"]["balanced"]),8)
        for key in ("protected","targets","supervised"):
            altered = deepcopy(pair)
            altered[1][key] -= 1
            with self.assertRaises(ValueError):
                audit_balanced(*altered)
        for key,value in (("raw","00"),("generated",[99])):
            altered = deepcopy(pair)
            altered[0]["repeat"][q.prompt(joint.EXTRA[-1])][key] = value
            with self.assertRaisesRegex(ValueError,"unverified competing"):
                audit_balanced(*altered)

    def test_alternative_plan(self):
        older = q.TASKS+paired.TASKS
        for bank in (joint,trial,prior,prior.previous,prior.mixed,prior.mixed.span,prior.mixed.previous):
            older += sum(bank.BANKS.values(),[])
        fresh = sum(list(alt.BANKS.values())[1:],[])
        self.assertTrue(set(map(q.prompt,older)).isdisjoint(map(q.prompt,fresh)))
        self.assertEqual(len(set(map(q.prompt,sum(alt.BANKS.values(),[])))),58)
        self.assertNotIn(alt.PACKET,alt.REPAIRS)
        ids = {}
        for t in alt.DEVELOPMENT:
            ids[q.prompt(t)] = (1,)
            ids[q.prompt(t)+" "+t[2]] = (1,2)
        a,b = alt.plan(ids,lambda *args:args)
        self.assertEqual(a[1:],b[1:])
        self.assertEqual(a[1][-1],(alt.PACKET,2,3,False))

    def test_alternative_audit(self):
        pair = self.fixture(alt,[(17,31,64),(17,31,75)])
        result = audit_alternative(*pair)
        self.assertEqual(pair[1]["evidence"]["repaired_cases"],16)
        self.assertTrue(result["alternative"]["packet"]["same_path"])
        self.assertTrue(result["alternative"]["packet"]["operator_correct"])
        for key in ("protected","targets","supervised"):
            altered = deepcopy(pair)
            altered[1][key] -= 1
            with self.assertRaises(ValueError):
                audit_alternative(*altered)
        p = q.prompt(alt.PACKET)
        pair[0]["before"][p]["predictions"][1] = 609
        with self.assertRaisesRegex(ValueError,"conditional failure"):
            audit_alternative(*pair)
        pair[0]["before"][p]["predictions"][1] = 760
        pair[0]["repeat"][p]["generated"] = [320]
        with self.assertRaisesRegex(ValueError,"alternative answer"):
            audit_alternative(*pair)

    def test_conditional_target_check(self):
        t = alt.PACKET
        p = q.prompt(t)
        ids = {p:(1,),p+" "+t[2]:(1,4247),p+q.canonical(t):(1,4247,609,7)}
        header = "row\tposition\ttarget\tpredicted\tnll\n"
        with patch.object(q,"encode",return_value=ids), patch("subprocess.check_output") as cli:
            cli.return_value = header+"0\t2\t609\t760\t1.5\n"
            alt.check_operator("cli","model")
            cli.return_value = header+"0\t2\t609\t609\t0.5\n"
            with self.assertRaisesRegex(ValueError,"did not reproduce"):
                alt.check_operator("cli","model")

    def fixture(self,bank,configs):
        good = {q.prompt(t):dict(raw=q.canonical(t).encode().hex(),tokens=2,nll=1.,losses=[.5,1.5],
                                predictions=[1,2],generated=[1,2],first_ms=1.)
                for t in sum(bank.BANKS.values(),[])}
        good[q.prompt(trial.NESTED)].update(
            raw=b" (red_bits & green_bits) | (green_bits & red_bits)\n\n".hex(),generated=prior.mixed.NESTED_IDS.copy())
        for i,t in enumerate(trial.UNIONS):
            raw = b" (arrivals | departures)\n\n" if i==0 else (q.canonical(t)+"\n").encode()
            good[q.prompt(t)].update(raw=raw.hex(),generated=trial.prior.UNION_IDS[i].copy())
        for i,t in enumerate(trial.GUARDS):
            good[q.prompt(t)].update(raw=(q.canonical(t)+"\n").encode().hex(),generated=[1]*(4+2*(i%2)))
        before = deepcopy(good)
        for t,raw in zip(prior.mixed.REPAIRS,prior.mixed.span.ERRORS,strict=True):
            before[q.prompt(t)]["raw"] = raw.hex()
        for t,op in zip(prior.previous.OPERATORS+trial.EXTRA,"&&&|&&",strict=True):
            before[q.prompt(t)]["raw"] = (q.canonical(t).replace("^",op)+"\n").encode().hex()
        if bank is alt:
            key = q.prompt(alt.PACKET)
            good[key].update(raw=b" (header & payload) | (payload & header)\n\n".hex(),
                             generated=alt.PACKET_IDS.copy(),tokens=4,losses=[1.]*4,predictions=[320,609,7729,271])
            before[key] = deepcopy(good[key])
            before[key]["predictions"][1] = 760
        if bank in (joint,alt):
            for t,raw in joint.ERRORS.items():
                before[q.prompt(t)]["raw"] = raw.hex()
        repeat = {q.prompt(t):deepcopy(before[q.prompt(t)]) for t in bank.DEVELOPMENT}
        pair = []
        for i,(n,targets,count) in enumerate(configs):
            c = SimpleNamespace(scope=q.SCOPE,parent=q.BASE,digest=str(i+1)*64)
            groups,e = q.evidence(c,before,good,good,123,bank.BANKS,bank.REPAIRS[:n],judge=q.semantic_hit)
            pair.append(dict(before=before,repeat=repeat,after=deepcopy(good),shadow=good,
                             results=groups,evidence=asdict(e),decision="rejected",scorer="bits-v2",
                             fit_seconds=1.,supervised=n,targets=targets,protected=count,
                             compact=True,shared_scores=True))
        return pair

    def test_audit(self):
        pair = self.fixture(trial,[(8,14,44),(10,16,64)])
        report = audit_contrast(*pair)
        self.assertEqual(len(report["correct_triplets"]["contrast"]),8)
        pair[1]["after"][q.prompt(trial.GUARDS[0])]["losses"][0] = .9
        with self.assertRaisesRegex(ValueError,"inconsistent token"):
            audit_contrast(*pair)

    def test_branch_output(self):
        body = "row\tadapter\tgenerated_ids\n0\tbase\t1 2\n0\tcandidate\t\n"
        self.assertEqual(read_output(body,["base","candidate"],1),[[1,2],[]])
        for bad in (body.replace("base","candidate"),body.replace("1 2","-1"),body+"\n",body[:19]):
            with self.assertRaises(ValueError):
                read_output(bad,["base","candidate"],1)

    def test_shared_scores_all_or_nothing(self):
        t = trial.PRIMARY[0]
        p = q.prompt(t)
        ids = {p:(1,),p+q.canonical(t):(1,2)}
        body = "row\tadapter\tposition\ttarget\tpredicted\tnll\n0\tbase\t1\t2\t3\t1.5\n0\ta\t1\t2\t2\t0.1\n"
        before,after = {p:{}},{p:{}}
        def score(output):
            with patch("experiments.down_scores.subprocess.check_output",return_value=output):
                compare("cli","model",[t],ids,before,[(SimpleNamespace(path="tmp",digest="a"),after)])
        with self.assertRaises(ValueError):
            score(body.replace("0.1","nan"))
        self.assertFalse(before[p] or after[p])
        score(body)
        self.assertEqual(before[p]["predictions"],[3])
        self.assertEqual(after[p]["nll"],.1)

    def test_identical_answers_across_instructions(self):
        from experiments.analyze_contrast import analyze
        group = joint.TRIPLES[6]
        ids,rows = {},{}
        for i,t in enumerate(group):
            p = q.prompt(t)
            ids[p],ids[p+" "+t[2]],ids[p+q.canonical(t)] = (1,),(1,2),(1,2,3+i,6)
            rows[p] = dict(raw=q.canonical(group[2]).encode().hex(),generated=[2,5,6],
                           tokens=3,predictions=[2,5,6])
        report = analyze(rows,ids,[group])
        self.assertEqual(report["identical_outputs"],["packet_flags"])
        self.assertEqual(report["conditional_triples"],[])
        rows[q.prompt(group[0])]["raw"] = q.canonical(group[0]).encode().hex()
        self.assertFalse(analyze(rows,ids,[group])["identical_outputs"])

    def test_loss_contributions(self):
        from experiments.analyze_contrast import loss_changes
        t = trial.PRIMARY[0]
        p = q.prompt(t)
        ids = {p:(1,),p+" "+t[2]:(1,2,3),p+q.canonical(t):(1,2,3,4,5)}
        a = {p:dict(tokens=4,raw=b" 0\n".hex(),generated=[6],predictions=[1,8,4,9],
                    losses=[1,2,3,4],nll=2.5)}
        b = {p:dict(a[p],losses=[.5,1,4,2.5],nll=2.)}
        parts = loss_changes(a,b,ids,[(t,)])["^"]
        self.assertEqual(parts,dict(operand=.375,operator=-.25,suffix=.375))
        self.assertEqual(sum(parts.values()),q.metrics([t],a,b)["gain"])
        b[p]["losses"].pop()
        with self.assertRaises(ValueError):
            loss_changes(a,b,ids,[(t,)])

    def test_prefix_diagnosis_keeps_equivalent_success(self):
        from experiments.analyze_contrast import diagnose
        t = trial.PRIMARY[0]
        p = q.prompt(t)
        ids = {p:(1,),p+" "+t[2]:(1,2,3),p+q.canonical(t):(1,2,3,4,5)}
        row = dict(tokens=4,raw=b" 0\n".hex(),generated=[6],predictions=[1,8,4,9])
        self.assertEqual(diagnose(t,ids,row),("before_operator",True))
        row["generated"] = [2,3,9]
        self.assertEqual(diagnose(t,ids,row),("operator",True))
        row["generated"] = [2,3,4,6]
        self.assertEqual(diagnose(t,ids,row),("after_operator",True))
        row["raw"] = f" {t[3]} ^ {t[2]}\n".encode().hex()
        row["generated"] = [8,4,2]
        self.assertEqual(diagnose(t,ids,row),("correct",True))
        row["tokens"] = 3
        with self.assertRaises(ValueError):
            diagnose(t,ids,row)
