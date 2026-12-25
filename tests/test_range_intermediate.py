from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments import range_intermediate as trial
from experiments import range_joint as prior, range_joint_eval as audit


class IntermediateReplay(unittest.TestCase):
    def test_only_first_wrong_decision(self):
        case = (78,8,True)
        self.assertEqual(trial.guard(case,"[78, 79, 78]"),9)
        self.assertEqual(trial.guard(case,"[78, 79]"),7)
        self.assertIsNone(trial.guard(case,"[79, 79, 78]"))
        self.assertIsNone(trial.guard(case,"[78, 79, 90]"))
        self.assertIsNone(trial.guard(case,"[78, 79"))
        self.assertIsNone(trial.guard((179,2,True),"[179, 170]"))
        self.assertIsNone(trial.guard((79,2,True),"[79, 80, 81]"))

    def test_separate_prompt_and_generation_budgets(self):
        fresh = sum(trial.panels().values(),[])
        extra = sum(prior.panels().values(),[])
        history = audit.history(dict(additional=extra))
        self.assertEqual([limit for _,limit in history],[48]*4+[80])
        tasks = sum([cases for cases,_ in history],[])+fresh
        self.assertEqual(len(tasks),320)
        self.assertEqual(len({prior.r.prompt(*c) for c in tasks}),320)
        for i,n,h in fresh:
            self.assertLess(len(str(list(range(i,i+n)))),80)

    def test_replay_prefix(self):
        c = (79,2,True)
        spec = dict(train=[],protect=[],intermediate=[(c,3),(c,5)])
        a = SimpleNamespace(build=Path("build"),model="test")
        tokens = b"1 2\n58 22 24 11 220 23 15 60\n"
        with patch.object(prior.subprocess,"check_output",return_value=2*tokens):
            self.assertEqual(prior.encode(a,spec),
                             (b"5 1 2 58 22 24 11\n7 1 2 58 22 24 11 220 23\n",2))
            for k in (-1,0,4,7,8):
                spec["intermediate"][-1] = c,k
                with self.assertRaises(ValueError):
                    prior.encode(a,spec)
        spec["intermediate"] = [(c,5)]
        with patch.object(prior.subprocess,"check_output",return_value=tokens.replace(b"23",b"22")):
            with self.assertRaises(ValueError):
                prior.encode(a,spec)

    def test_complete_answers_separate_from_later_failures(self):
        c = (79,3,True)
        for text,status in [("[78]","earlier"),("[79, 79]","same"),("[79, 80]","later"),
                            ("[79, 80, 81]","correct")]:
            rows = {c:dict(text=text,ok=status=="correct")}
            results = audit.replay_outcomes([(c,5)],rows)
            self.assertEqual(results["carry"][status],1)
            self.assertEqual(sum(results["carry"].values()),1)

    def test_probe_uses_correct_history_before_punctuation(self):
        from experiments.range_prefix_probe import first_error
        c = (95,2,True)
        self.assertEqual(first_error(c,dict(text="[95]")),("[95",",","]"))
        self.assertEqual(first_error(c,dict(text="[95, 96, 97]")),("[95, 96","]",","))
        for bad in ("[95, 96]","[95, 96","[96]"):
            with self.assertRaises(ValueError):
                first_error(c,dict(text=bad))

    def test_prefix_tokenization_must_be_unchanged(self):
        from experiments.range_prefix_probe import verify_prefixes
        a = SimpleNamespace(build=Path("build"),model="test")
        inputs = {(95,2,True):("[95",",","]")}
        with patch("subprocess.check_output",return_value=b"123\n123 58 24 20\n"):
            verify_prefixes(a,inputs)
        for raw in (b"123\n124 58 24 20\n",b"123\n123 58 24 20 60\n",b"123\n"):
            with patch("subprocess.check_output",return_value=raw):
                with self.assertRaises(ValueError):
                    verify_prefixes(a,inputs)

    def test_same_prompt_multiple_decisions(self):
        from experiments.range_prefix_probe import batches
        entries = [((i,8,True),len(str(i))+1) for i in range(30)]
        entries += [((29,8,True),7),((79,8,True),5)]
        groups = list(batches(entries))
        self.assertTrue(all(0<len(g)<=16 for g in groups))
        self.assertEqual([(case,len(prefix)) for group in groups
                          for case,(prefix,_,_) in group.items()],entries)
        with self.assertRaises(ValueError):
            list(batches([((79,8,True),4)]))

    def test_audit_does_not_freeze_known_parent_errors(self):
        from experiments.range_guard_audit import partition
        c = (79,8,True)
        def answer(good):
            arm = dict(choice="," if good else "]",close_minus_comma=-1 if good else 1)
            return dict(case=c,offset=3,observed=None,replayed=True,expected=",",
                        base=arm,parent=arm,candidate=arm)
        def groups(cpu,metal):
            return partition([(c,3)],dict(cpu=cpu,metal=metal))
        for left,right,key in [(True,True,"preserve"),(False,False,"correct"),(True,False,"disagree")]:
            self.assertEqual(groups([answer(left)],[answer(right)])[key],[(c,3)])
        invalid = answer(True)
        invalid["parent"]["close_minus_comma"] = 1
        for bad in ([],[invalid],[answer(True)]*2,[dict(answer(True),expected="]")]):
            with self.assertRaises(ValueError):
                groups(bad,[answer(False)])
