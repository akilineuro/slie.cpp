"""Release-independent, paired native measurements on synthetic local fixtures."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from slie_cpp.calibration import Calibration
from slie_cpp.evaluation.checkpoint import Assessment, Completion, eligible
from slie_cpp.evaluation.engine import sha


class FrozenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

        def model(name):
            path = self.root / name
            path.write_text(name)
            return path, sha(path)

        self.original, self.parent, self.candidate = map(
            model, ("original", "parent", "candidate")
        )
        header = (9,) * 64
        self.encoded = (
            header,
            (1,),
            (2,),
            (3,),
            header + (1,),
            header + (2,),
            header + (3,),
        )
        self.truth = [(4, b"r"), (5, b"keep"), (6, b"h")]
        self.before = [(8, b"?"), self.truth[1], (8, b"?")]
        self.panel = Assessment(
            Calibration(self.original[0], ("prompt", "retention", "test"), "preamble"),
            tuple(
                (group, *expected)
                for group, expected in zip(
                    ("repair", "retention", "held_out"), self.truth, strict=True
                )
            ),
            self.encoded,
            self.original[1],
        )

    def test_completion_losses_are_aggregated_without_changing_grades(self):
        from slie_cpp.evaluation.checkpoint import completion_failure
        self.assertEqual(completion_failure(False,b"keep",True,b"keep"),"first_token")
        self.assertEqual(completion_failure(True,b"ke",True,b"keep"),"short_answer")
        self.assertEqual(completion_failure(True,b"kite",True,b"keep"),"different_bytes")
        self.assertIsNone(completion_failure(True,b"keep",True,b"keep"))
        panel = replace(self.panel,completion=Completion((b"reply",b"keep",b"hello"),4,"line"))
        bad = ((8,),(b"?",),"stop",b"?",True)
        keep = ((5,8),(b"keep",b"\n"),"stop",b"keep",True)
        extra = ((5,7),(b"keep",b" private"),"length",b"keep private",False)
        missing = ((5,),(b"keep",),"length",b"keep",False)
        def capture(path,*args):
            if path == self.candidate[0]:
                return dict(plain=[bad,extra,bad],cached=[bad,missing,bad])
            return dict(plain=[bad,keep,bad],cached=[bad,keep,bad])
        with patch.object(Calibration,"encode",return_value=self.encoded), patch(
                "slie_cpp.evaluation.checkpoint.capture",side_effect=capture):
            measured = panel.measure(self.root,self.parent,self.candidate)
        self.assertFalse(measured["passed"])
        for role in ("original","parent"):
            losses = measured["completion_losses"][role]
            self.assertEqual(losses["plain"]["retention"],{"extra_bytes":1})
            self.assertEqual(losses["catalog"]["retention"],{"missing_stop":1})
            self.assertEqual(losses["plain"]["held_out"],{})
            self.assertEqual(measured["first_token"][role]["plain"]["retention"],[[True,True]])
        self.assertNotIn("private",json.dumps(measured))

    def test_domain_labels_are_optional_frozen_and_ordered(self):
        original = self.panel.manifest
        panel = replace(self.panel, retention_domains=("reading",))
        self.assertNotEqual(panel.manifest, original)
        self.assertNotEqual(
            panel.manifest, replace(panel, retention_domains=("logic",)).manifest
        )
        self.assertEqual(original, replace(panel, retention_domains=None).manifest)
        self.assertNotIn(b"reading", panel.manifest)
        for labels in ((), ["code"], ("a", "b"), ("a b",), ("",), ("q" * 49,), (1,)):
            with self.assertRaises(ValueError):
                replace(panel, retention_domains=labels)

    def test_minimums_are_pinned_and_feasible(self):
        rule = (("reading", 1),)
        with self.assertRaises(ValueError):
            replace(self.panel, domain_minimums=rule)
        panel = replace(self.panel, retention_domains=("reading",))
        strict = replace(panel, domain_minimums=rule)
        self.assertNotEqual(strict.manifest, panel.manifest)
        self.assertEqual(replace(strict, domain_minimums=None).manifest, panel.manifest)
        for bad in (
            (),
            list(rule),
            (["reading", 1],),
            rule + rule,
            (("unknown", 1),),
            (("reading", True),),
            (("reading", 0),),
            (("reading", 2),),
            (("reading", 1.0),),
        ):
            with self.subTest(rule=bad), self.assertRaises(ValueError):
                replace(panel, domain_minimums=bad)

    def test_first_token_policy_is_per_reference_and_context(self):
        self.panel = replace(
            self.panel,
            retention_domains=("reading",),
            domain_minimums=(("reading", 1),),
        )
        parent = self.both(self.before)
        parent["plain"] = [(7, b"?")] * 3
        result = self.run_panel(self.both(self.before), parent, self.both(self.truth))
        self.assertEqual(
            result["domain_shortfalls"],
            [["first_token", "parent", "plain", "reading", 0, 1]],
        )
        self.panel.check_domain_evidence(result)
        result["domain_shortfalls"] = []
        with self.assertRaises(PermissionError):
            self.panel.check_domain_evidence(result)

    def test_domain_baseline_depends_on_reference_and_context(self):
        self.panel = replace(self.panel, retention_domains=("reading",))
        original = self.both(self.before)
        parent = self.both(self.before)
        parent["plain"] = [(7, b"?")] * 3
        edited = self.both(self.truth)
        measured = self.run_panel(original, parent, edited)
        fields = measured["retention_domains"]["first_token"]
        self.assertEqual(fields["original"]["plain"]["reading"]["kept"], 1)
        self.assertEqual(fields["parent"]["plain"]["reading"]["coverage"], "none")
        self.assertEqual(fields["parent"]["plain"]["reading"]["gains"], 1)
        self.assertEqual(fields["parent"]["catalog"]["reading"]["coverage"], "single")
        self.assertFalse(measured["passed"])
        self.panel.check_domain_evidence(measured)
        fields["parent"]["catalog"]["reading"]["kept"] = True
        with self.assertRaises(PermissionError):
            self.panel.check_domain_evidence(measured)

    def test_prior_gains_bind_complete_answers_and_context(self):
        from slie_cpp.checkpoint_worker import check_manifest
        from slie_cpp.evaluation import gains

        policy = Completion((b"reply", b"keep", b"hello"), 4, "line")
        panel = replace(self.panel, completion=policy)
        m = json.loads(panel.manifest)
        self.assertNotIn(b"hello", panel.manifest)
        cases = {
            mode: {"retention": [[True, True]], "held_out": [[False, True]]}
            for mode in ("plain", "catalog")
        }
        report = {"results": cases, "first_token": cases}
        required = gains.coverage(m, m[gains.KEY], True, [], report)
        self.assertEqual(len(required), 8)
        train = [{"repair": True, "x": [1]}]
        check_manifest(panel.manifest, train, prior_gains=required)
        for changed in (
            self.panel,
            replace(panel, completion=replace(policy, stop="eos")),
            replace(panel, completion=replace(policy, max_tokens=5)),
            replace(panel, completion=replace(policy, answers=(b"reply", b"keep", b"hi"))),
            replace(panel, encoded=(*self.encoded[:-1], self.encoded[0] + (99,))),
            replace(panel, encoded=(*self.encoded[:3], (99,), *self.encoded[4:])),
        ):
            with self.assertRaisesRegex(ValueError, "prior independent gains"):
                check_manifest(changed.manifest, train, prior_gains=required)
        for bad in (None, {}, {"retention": [], "held_out": []},
                    {"retention": [[1, 2]], "held_out": [[1, 2]]}):
            with self.assertRaises(ValueError):
                gains.coverage(m, bad, True, required)

    def test_targets_rule_prefix_and_order_are_bound(self):
        old = json.loads(self.panel.manifest)
        for changed in (
            replace(self.panel, targets=(("repair", 7, b"r"), *self.panel.targets[1:])),
            replace(
                self.panel, targets=(("repair", 4, b"changed"), *self.panel.targets[1:])
            ),
            replace(self.panel, bank=replace(self.panel.bank, header="different")),
            replace(self.panel, bank=replace(self.panel.bank, slots=2048)),
            replace(
                self.panel,
                bank=replace(self.panel.bank, prompts=("test", "retention", "prompt")),
            ),
        ):
            updated = json.loads(changed.manifest)
            for mode in ("plain", "catalog"):
                self.assertEqual(updated[mode], old[mode])
            self.assertNotEqual(updated["protocol"], old["protocol"])
        with patch("slie_cpp.evaluation.checkpoint._SCORER", "changed"):
            self.assertNotEqual(old, json.loads(self.panel.manifest))
        for text in (b"preamble", b"prompt", b"keep"):
            self.assertNotIn(text, self.panel.manifest)

    def run_panel(self, orig, previous, edited):
        with (
            patch.object(Calibration, "encode", return_value=self.panel.encoded),
            patch.object(Calibration, "capture", side_effect=[orig, previous, edited]),
        ):
            return self.panel.measure(self.root, self.parent, self.candidate)

    @staticmethod
    def both(rows):
        return {"plain": rows, "cached": rows}

    def test_parent_must_reproduce_prior_completion_in_earned_context(self):
        from slie_cpp.evaluation import gains

        old = replace(self.panel,completion=Completion((b"reply",b"keep",b"hello"),4,"line"))
        manifest = json.loads(old.manifest)
        cases = {mode: {"retention":[[True,True]],"held_out":[[False,mode=="plain"]]}
                 for mode in ("plain","catalog")}
        required = gains.coverage(manifest,manifest[gains.KEY],True,[],
                                  {"results":cases,"first_token":cases})
        self.assertEqual(len(required),6)
        header = self.encoded[0]
        roots = ((1,),(2,),(3,),(4,))
        panel = replace(old,bank=replace(old.bank,prompts=(*old.bank.prompts,"fresh")),
                        encoded=(header,*roots,*(header+x for x in roots)),
                        targets=(*old.targets[:2],("retention",6,b"h"),("held_out",8,b"w")),
                        completion=Completion((*old.completion.answers,b"world"),4,"line"))
        bad = ((0,),(b"?",),"stop",b"?",True)
        base = [bad,((5,),(b"keep",),"stop",b"keep",True),bad,bad]
        for text, stopped, ok in ((b"hi",True,False),(b"hello",False,False),(b"hello",True,True)):
            plain = base.copy()
            plain[2] = ((6,),(b"h",),"stop",text,stopped)
            with (patch.object(Calibration,"encode",return_value=panel.encoded),
                  patch("slie_cpp.evaluation.checkpoint.capture",
                        side_effect=[self.both(base),dict(plain=plain,cached=base)]) as capture):
                result = panel.readiness(self.root,self.parent,prior_gains=required)
            self.assertEqual(capture.call_count,2)
            self.assertEqual(result["passed"],ok)
            self.assertEqual(result["blockers"],[] if ok else
                             [["complete","parent","plain","retention","prior_gain_missing"]])
            self.assertFalse(any(key in json.dumps(result) for key in required))

    def test_readiness_identifies_reference_context_and_panel(self):
        original = self.both(self.before)
        original["cached"] = self.truth
        parent = self.both(self.before)
        parent["plain"] = [(7, b"?")] * 3
        with (
            patch.object(Calibration, "encode", return_value=self.encoded),
            patch.object(Calibration, "capture", side_effect=[original, parent]),
        ):
            result = self.panel.readiness(self.root, self.parent)
        self.assertFalse(result["passed"])
        self.assertEqual(
            result["blockers"],
            [
                ["first_token", "original", "catalog", "repair", "no_possible_gain"],
                ["first_token", "original", "catalog", "held_out", "no_possible_gain"],
                ["first_token", "parent", "plain", "retention", "no_correct_reference"],
            ],
        )
        self.assertNotIn("prompt", json.dumps(result))

    def test_readiness_requires_correct_completion_and_stop(self):
        panel = replace(self.panel, completion=Completion((b"r", b"keep", b"h"), 3))
        raw = [((i,), (piece,), "stop", piece, False) for i, piece in self.before]
        with (
            patch.object(Calibration, "encode", return_value=self.encoded),
            patch(
                "slie_cpp.evaluation.checkpoint.capture", return_value=self.both(raw)
            ) as capture,
        ):
            result = panel.readiness(self.root, self.original)
        capture.assert_called_once()
        self.assertEqual(
            result["blockers"],
            [
                ["complete", role, mode, "retention", "no_correct_reference"]
                for role in ("original", "parent")
                for mode in ("plain", "catalog")
            ],
        )

    def test_readiness_requires_initial_gain_even_if_suffix_fails(self):
        panel = replace(self.panel, completion=Completion((b"r", b"keep", b"h"), 3))
        raw = [((i,), (piece,), "stop", piece, i == 5) for i, piece in self.truth]
        with (
            patch.object(Calibration, "encode", return_value=self.encoded),
            patch(
                "slie_cpp.evaluation.checkpoint.capture", return_value=self.both(raw)
            ),
        ):
            result = panel.readiness(self.root, self.parent)
        self.assertEqual(len(result["blockers"]), 8)
        self.assertTrue(
            all(
                row[0] == "first_token" and row[-1] == "no_possible_gain"
                for row in result["blockers"]
            )
        )

    def test_readiness_detects_changed_original_after_parent(self):
        def change(path, *args, **kwargs):
            if path == self.parent[0]:
                self.original[0].write_bytes(b"changed")
            return self.both(self.before)

        with (
            patch.object(Calibration, "encode", return_value=self.encoded),
            patch.object(Calibration, "capture", side_effect=change),
            self.assertRaisesRegex(PermissionError, "references changed"),
        ):
            self.panel.readiness(self.root, self.parent)

    def test_only_original_loses(self):
        current = self.both(self.before)
        after = self.both(self.truth)
        original = self.both(self.truth)
        result = self.run_panel(original, current, after)
        self.assertTrue(eligible(result["comparisons"]["parent"]))
        self.assertFalse(result["passed"])  # No new gains over original.
        before = [*self.before, self.truth[2]]
        self.panel = replace(
            self.panel,
            bank=replace(self.panel.bank, prompts=(*self.panel.bank.prompts, "extra")),
            encoded=(
                *self.encoded[:4],
                (7,),
                *self.encoded[4:],
                self.encoded[0] + (7,),
            ),
            targets=(*self.panel.targets, ("held_out", 6, b"h")),
        )
        result = self.run_panel(
            self.both(before),
            self.both(self.before + [(7, b"z")]),
            self.both(self.truth + [(7, b"z")]),
        )
        self.assertTrue(eligible(result["comparisons"]["parent"]))
        self.assertFalse(result["passed"])
        self.assertEqual(
            result["comparisons"]["original"]["plain"]["held_out"],
            [[False, True], [True, False]],
        )

    def test_both_must_gain_and_preserve_in_each_mode(self):
        old = self.both(self.before)
        self.assertTrue(self.run_panel(old, old, self.both(self.truth))["passed"])
        for bad in ((1, b"keep"), (5, b"different")):
            edited = self.both(self.truth)
            edited["cached"] = [self.truth[0], bad, self.truth[2]]
            self.assertFalse(self.run_panel(old, old, edited)["passed"])
        with self.assertRaises(ValueError):
            self.run_panel(old, old, self.both(self.truth[:-1]))

    def test_drift_before_scoring(self):
        with (
            patch.object(Calibration, "encode", return_value=()),
            self.assertRaisesRegex(PermissionError, "tokenizer"),
        ):
            self.panel.measure(self.root, self.parent, self.candidate)
        self.original[0].write_text("changed")
        with self.assertRaisesRegex(PermissionError, "model"):
            self.panel.measure(self.root, self.parent, self.candidate)

    def test_training_obligations_bind_context_completion_and_role(self):
        from slie_cpp.checkpoint_worker import check_manifest, _check_demo_replay
        from slie_cpp.evaluation import gains
        from types import SimpleNamespace

        policy = Completion((b"reply", b"keep", b"hello"),4,"line")
        panel = replace(self.panel, completion=policy)
        m = json.loads(panel.manifest)
        both = {mode: {"repair":[[False,True]]} for mode in ("plain","catalog")}
        report = {"results":both,"first_token":both}
        required = gains.coverage(m,m[gains.DEMO],True,[],report,demonstrations=True)
        self.assertEqual(len(required),4)
        rows = [dict(x=[1],target=4,guard="confidence",repair=False)]
        check_manifest(panel.manifest,rows,prior_demos=required)
        for other in (self.panel,replace(panel,completion=replace(policy,max_tokens=5)),
                      replace(panel,completion=replace(policy,answers=(b"run",b"keep",b"hello"))),
                      replace(panel,encoded=(*panel.encoded[:4],(11,),*panel.encoded[5:]))):
            with self.assertRaisesRegex(ValueError,"prior demonstrations"):
                check_manifest(other.manifest,rows,prior_demos=required)
        without = dict(m)
        del without[gains.DEMO]
        with self.assertRaisesRegex(ValueError,"prior demonstration"):
            check_manifest(json.dumps(without).encode(),rows,prior_demos=required)
        with self.assertRaisesRegex(ValueError,"no longer reproduced"):
            gains.coverage(m,m[gains.DEMO],True,required,report,demonstrations=True)
        with self.assertRaisesRegex(ValueError,"prior independent"):
            gains.coverage(m,m[gains.KEY],True,required)
        grant = SimpleNamespace(ids=(1,4),first=1,replay_only=True)
        with self.assertRaisesRegex(PermissionError,"missing prior demonstration"):
            _check_demo_replay(panel,required,[],rows,False)
        with self.assertRaisesRegex(PermissionError,"stop"):
            _check_demo_replay(panel,required,[grant],rows,False)
        with self.assertRaisesRegex(PermissionError,"protected first token"):
            _check_demo_replay(panel,required,[grant],[dict(x=[1],repair=True)],False)
        combined = replace(panel,targets=(("repair",4,b"reply\n"),*panel.targets[1:]))
        m = json.loads(combined.manifest)
        required = gains.coverage(m,m[gains.DEMO],True,[],report,demonstrations=True)
        _check_demo_replay(combined,required,[grant],rows,False)

    def test_cached_only_sequence_requires_verified_suffix_and_stop(self):
        from types import SimpleNamespace
        from slie_cpp.checkpoint_worker import _check_prefixed_demos
        from slie_cpp.evaluation import gains
        from slie_cpp.replay_context import ReplayInfeasible

        panel = replace(self.panel, completion=Completion((b"reply",b"keep",b"hello"),4,"line"))
        m = json.loads(panel.manifest)
        scores = {mode: {"repair":[[False,mode=="catalog"]]} for mode in ("plain","catalog")}
        report = dict(results=scores,first_token=scores)
        required = gains.coverage(m,m[gains.DEMO],True,[],report,demonstrations=True)
        context = SimpleNamespace(encoded=(self.encoded[0],(1,),self.encoded[4]),
                                  targets=((4,8,9),),protected=(3,))
        _check_prefixed_demos(panel,required,context)
        for n in (0,1,2):
            context.protected = (n,)
            with self.assertRaisesRegex(ReplayInfeasible, "incomplete prefixed"):
                _check_prefixed_demos(panel,required,context)
        context.protected = (3,)
        context.encoded = (self.encoded[0],(2,),self.encoded[5])
        with self.assertRaisesRegex(ReplayInfeasible, "missing prefixed"):
            _check_prefixed_demos(panel,required,context)

    def test_cached_only_repair_gain_is_rechecked_without_assigning_plain_replay(self):
        from slie_cpp.evaluation import gains
        m = json.loads(self.panel.manifest)
        report = {"results":{mode:{"repair":[[False, mode=="catalog"]]}
                             for mode in ("plain","catalog")}}
        required = gains.coverage(m,m[gains.DEMO],False,[],report,demonstrations=True)
        self.assertEqual(len(required),1)
        self.assertEqual(gains.replay_obligations(m,required),{})
        with (patch.object(Calibration,"encode",return_value=self.encoded),
              patch.object(Calibration,"capture",return_value=self.both(self.before))):
            result = self.panel.readiness(self.root,self.parent,prior_demos=required)
        self.assertFalse(result["passed"])
        self.assertEqual(result["blockers"],
                         [["first_token","parent","catalog","repair","prior_gain_missing"]])
