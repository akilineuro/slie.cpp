"""Canonical replay across native cache and recomputed prefix paths."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from slie_cpp.calibration import Calibration, _Response
from slie_cpp.deployment import Repair
from slie_cpp.evaluation.completion import Completion
from slie_cpp.evaluation.engine import sha
from slie_cpp.replay_context import ReplayContext


class PairedReplay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"model"
        self.path.write_bytes(b"model")
        self.digest = sha(self.path)
        self.record = Repair("local",time.time()+300,1,(1,2),True,True,True,True,replay_only=True)
        self.engine = Mock()
        self.engine.repair_bytes.side_effect = lambda ids: b"alpha" if ids==(1,) else b"answer"
        self.head = (7,)*64
        # The header and prompt merge at their boundary, so a concatenation
        # of independently tokenized strings would protect the wrong prefix.
        self.prefix = self.head+(9,)
        self.panel = SimpleNamespace(bank=Calibration(self.path,("alpha",),"header"),
            completion=None,targets=(("repair",2,b"answer"),),
            encoded=(self.head,(1,),self.prefix))
        self.encode = self.enterContext(patch.object(Calibration,"encode",return_value=self.panel.encoded))
        self.capture = self.enterContext(patch.object(Calibration,"capture",return_value={
            k:[(2,b"answer")] for k in ("plain","cached","header")}))
        self.authorize = Mock(return_value=None)

    def prepare(self,reserved=()):
        return ReplayContext.prepare(self.engine,self.path,self.digest,Path("."),[self.record],
            self.panel,reserved,[dict(x=[1])],self.authorize)

    def review(self, context):
        return context.review(self.path,self.digest,Path("."),self.authorize)

    def test_prefixed_guard_is_never_a_repair(self):
        context = self.prepare()
        self.assertEqual(context.rows(),[dict(x=list(self.prefix),target=2,repair=False,guard="confidence")])
        self.assertTrue(self.review(context)["passed"])
        self.capture.return_value.update(cached=[(3,b"other")],header=[(3,b"other")])
        result = self.review(context)
        self.assertEqual(result["losses"],dict(plain=0,cached=1))
        self.assertFalse(result["passed"])
        self.assertNotIn("alpha",repr(context))

    def test_plain_repair_keeps_cached_success_without_guarding_plain_mistake(self):
        self.record = replace(self.record, replay_only=False)
        self.capture.return_value["plain"] = [(7,b"wrong")]
        plan = self.prepare()
        self.assertEqual(plan.plain_lengths,(0,))
        self.assertEqual(plan.rows(),[dict(x=list(self.prefix),target=2,repair=False,guard="confidence")])
        self.capture.return_value["plain"] = [(2,b"answer")]
        self.assertTrue(self.review(plan)["passed"])
        self.assertEqual(self.review(plan)["cached_only"],1)
        self.capture.return_value.update(cached=[(7,b"wrong")],header=[(7,b"wrong")])
        self.assertEqual(self.review(plan)["losses"],dict(plain=0,cached=1))

    def test_unverified_cached_winner_never_enters_fit(self):
        self.capture.return_value.update(cached=[(3,b"other")],header=[(3,b"other")])
        context = self.prepare()
        self.assertEqual(context.rows(),[])
        self.assertEqual(self.review(context)["full_cached"],0)

    def test_partial_answer_protects_only_verified_leading_decisions(self):
        self.record = replace(self.record,ids=(1,2,3,4))
        self.panel.completion = Completion((b"answer",),3,"line")
        full = _Response((2,3,4),(b"a",b"nswer",b"\n"),None,True)
        partial = _Response((2,9),(b"a",b"\n"),None,True)
        self.capture.return_value = dict(plain=[full],cached=[partial],header=[partial])
        context = self.prepare()
        self.assertEqual([r["target"] for r in context.rows()],[2])
        self.capture.return_value = dict(plain=[full],cached=[full],header=[full])
        self.assertTrue(self.review(context)["passed"])
        context = self.prepare()
        self.assertEqual([r["target"] for r in context.rows()],[2,3,4])
        self.assertEqual(context.rows()[-1]["x"],list(self.prefix+(2,3)))
        self.capture.return_value = dict(plain=[full],cached=[partial],header=[partial])
        self.assertFalse(self.review(context)["passed"])

    def test_cached_and_recomputed_must_agree_before_and_after(self):
        context = self.prepare()
        self.capture.return_value["header"] = [(4,b"changed")]
        with self.assertRaises(PermissionError):
            self.prepare()
        self.assertEqual(self.review(context)["cache_mismatches"],1)
        self.assertFalse(self.review(context)["passed"])

    def test_rejects_nested_reserved_prompt_and_wrong_tokenization(self):
        for other in (self.prefix,self.prefix[:-1],self.prefix+(6,)):
            with self.assertRaises(PermissionError):
                self.prepare((other,))
        self.encode.return_value=(self.head,(6,),self.prefix)
        with self.assertRaises(PermissionError):
            self.prepare()
        self.capture.assert_not_called()

    def test_header_secret_excluded_before_capture(self):
        self.panel.bank=replace(self.panel.bank,header="password=")
        with self.assertRaises(PermissionError):
            self.prepare()
        self.encode.assert_not_called()

    def test_recheck_authority_and_candidate_identity(self):
        context = self.prepare()
        self.authorize.side_effect=PermissionError("revoked")
        with self.assertRaises(PermissionError):
            self.review(context)
        self.authorize.side_effect=None
        self.path.write_bytes(b"other")
        with self.assertRaises(PermissionError):
            self.review(context)
        self.assertEqual(self.capture.call_count,1)
