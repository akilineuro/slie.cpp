"""Public training readiness, with no evaluation rows or private observations."""
from dataclasses import replace
from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch

from slie_cpp.calibration import _Response
from slie_cpp.learning_runtime import PublicTask
from slie_cpp.public_batch import prepare
from slie_cpp.semantic_intake import IntegerVerdict
from slie_cpp.skill_preflight import SkillPolicy


class Skills(unittest.TestCase):
    def setUp(self):
        self.tasks = tuple(PublicTask(f"synthetic prompt {i}", 3, time.time()+120, True,
                                      "demo", (1, i, 10+i%2, 12)) for i in range(4))
        self.policy = SkillPolicy("authorized header", (((0, 1), (2, 3)),))
        self.plain = [b"0\n", b"1\n", b"0\n", b"0\n"]
        self.cached = self.plain.copy()
        self.auth = Mock(return_value=True)
        self.check = Mock(side_effect=lambda t, raw: IntegerVerdict(
            t.canonical[2]-10, int(raw)) if raw.endswith(b"\n") else None)
        for name, value in (("sha", "parent"), ("bind_task_tokens", None),
                            ("pieces", {10:(False,b"0"), 11:(False,b"1"), 12:(False,b"\n")})):
            self.enterContext(patch("slie_cpp.public_batch."+name, return_value=value))
        self.enterContext(patch("slie_cpp.calibration.Calibration.encode", return_value=()))
        self.capture = self.enterContext(patch("slie_cpp.calibration.Calibration.capture",
                                               side_effect=self.responses))

    def responses(self, *_):
        def items(raw):
            return [_Response((5,), (x,), "length", b"\n" in x) for x in raw]
        return dict(plain=items(self.plain), cached=items(self.cached), header=items(self.cached))

    def batch(self, **options):
        return prepare(Path("model"), Path("build"), self.tasks, scope="demo", parent="parent",
                       skill_policy=options.get("policy", self.policy), check=self.check,
                       reproduce=lambda t, _: self.plain[t.canonical[1]], authorize=self.auth)

    def test_eligible(self):
        b = self.batch()
        b._ready()
        family, = b.skill_report.families
        self.assertTrue(family.ready)
        self.assertEqual((family.shared_preserved_pairs, family.shared_repair_pairs), (1, 1))
        self.assertEqual(b.batch_size, 1)
        self.assertNotIn("authorized header", repr(b))
        self.assertNotIn("synthetic prompt", repr(b))
        with self.assertRaisesRegex(PermissionError, "header changed"):
            b.freeze(Path("model"), Path("build"), "swapped", retention=[], held_out=[])
        self.auth.return_value = False
        with self.assertRaisesRegex(PermissionError, "withdrawn"):
            b._ready()

    def test_constant_in_both_modes(self):
        self.plain = self.cached = [b"0\n"]*4
        self.batch(policy=None)._ready()
        b = self.batch()
        family, = b.skill_report.families
        for mode in (family.plain, family.cached):
            self.assertTrue(mode.constant)
            self.assertEqual((mode.replay, mode.repairs, mode.preserved_pairs), (2, 2, 0))
        with self.assertRaisesRegex(PermissionError, "insufficient"):
            b._ready()

    def test_no_cross_family_credit(self):
        b = self.batch(policy=SkillPolicy("header", (((0,1),), ((2,3),))))
        left, right = b.skill_report.families
        self.assertEqual(left.plain.repairs, 0)
        self.assertTrue(right.plain.constant)
        self.assertFalse(b.skill_report.ready)

    def test_separate_protection_and_acquisition(self):
        policy = SkillPolicy("header", (((0, 1),), ((2, 3),)), separate_roles=True)
        self.plain = self.cached = [b"0\n", b"1\n", b"2\n", b"2\n"]
        batch = self.batch(policy=policy)
        batch._ready()
        self.assertEqual([f.role for f in batch.skill_report.families], ["protect", "acquire"])
        self.assertEqual(batch.outcomes, ("replay", "replay", "repair", "repair"))
        self.assertTrue(batch.skill_report.families[1].plain.constant)
        # Correctly learning a constant response is not evidence of a preserved pair.
        self.assertEqual(batch.skill_report.families[1].shared_preserved_pairs, 0)
        self.assertFalse(self.batch(policy=replace(policy, separate_roles=False)).skill_report.ready)
        for cached in ([b"0\n", b"1\n", b"0\n", b"2\n"],
                       [b"0\n", b"1\n", b"2", b"2\n"],
                       [b"0\n", b"01\n", b"2\n", b"2\n"]):
            self.cached = cached
            with self.assertRaisesRegex(PermissionError, "insufficient"):
                self.batch(policy=policy)._ready()
        with self.assertRaisesRegex(ValueError, "mode"):
            self.batch(policy=replace(policy, separate_roles=1))

    def test_need_both_roles(self):
        policy = SkillPolicy("header", (((0, 1),), ((2, 3),)), separate_roles=True)
        for answers in ([b"2\n"]*4, [b"0\n", b"1\n"]*2):
            self.plain = self.cached = answers
            self.assertFalse(self.batch(policy=policy).skill_report.ready)

    def test_same_counts_different_examples(self):
        self.cached = [b"0\n", b"0\n", b"0\n", b"1\n"]
        family, = self.batch().skill_report.families
        self.assertEqual(family.plain, family.cached)
        self.assertEqual(family.selected_role_changes, 2)
        self.assertEqual(family.shared_preserved_pairs, 0)
        self.assertFalse(family.ready)

    def test_truncated_and_alternatives_do_not_prove_replay(self):
        self.cached = [b"0\n", b"01\n", b"0\n", b"0"]
        family, = self.batch().skill_report.families
        self.assertEqual((family.cached.unproven, family.cached.alternatives), (1, 1))
        self.assertEqual(family.cached.repairs, 0)
        self.assertFalse(family.ready)

    def test_contract_and_consent(self):
        for bad in ((), (((0,1),),), (((True,0), (2,3)),), (((0,1), (2,1)),)):
            with self.assertRaises(ValueError):
                self.batch(policy=replace(self.policy, families=bad))
        with self.assertRaises(ValueError):
            self.batch(policy=replace(self.policy, header="password=synthetic"))
        self.capture.assert_not_called()
        self.auth.assert_not_called()
        self.check.side_effect = lambda t, raw: IntegerVerdict(1,1)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.batch()
        self.capture.assert_not_called()

    def test_capture_integrity(self):
        for mode, error in (("header", "cache mismatch"), ("plain", "native generation")):
            data = self.responses()
            data[mode][0] = replace(data[mode][0], pieces=(b"1\n",))
            self.capture.side_effect = None
            self.capture.return_value = data
            with self.assertRaisesRegex(PermissionError, error):
                self.batch()

    def test_revocation_during_capture(self):
        def withdraw(*args):
            self.auth.return_value = False
            return self.responses()
        self.capture.side_effect = withdraw
        with self.assertRaisesRegex(PermissionError, "unauthorized"):
            self.batch()

    def test_secret_before_checker(self):
        self.cached[-1] = b"password=synthetic\n"
        with self.assertRaisesRegex(PermissionError, "excluded"):
            self.batch()
        self.assertFalse(any(call.args[1] == self.cached[-1] for call in self.check.call_args_list))
