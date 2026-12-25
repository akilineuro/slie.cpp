import unittest
from dataclasses import replace
from unittest.mock import patch

from repair_fixture import TokenFixture
from slie_cpp.deployment import Deployment, Repair
from slie_cpp.fact_learning import approve, prepare_facts, withdraw
from slie_cpp.knowledge import Observation
from slie_cpp.semantic_intake import IntegerVerdict, classify


class FactTests(unittest.TestCase):
    def setUp(self):
        self.now = self.enterContext(
            patch("slie_cpp.deployment.time.time", return_value=100.0)
        )
        self.parent = "1" * 64
        self.enterContext(patch("slie_cpp.fact_learning.sha", return_value=self.parent))
        self.encode = self.enterContext(
            patch("slie_cpp.fact_learning._run", return_value=b"1\n1 2 3\n")
        )
        self.d = Deployment(
            TokenFixture(),
            "demo",
            mode="auto",
            constant_schema={"FOO": ("registry", "tally")},
        )
        self.rows = (
            Observation("registry", 7, 90, 150),
            Observation("tally", 7, 92, 130),
        )
        self.rev = self.d.update_constant(
            "FOO", 0, self.rows, scope="demo", approved=True
        )
        self.policy = {
            "scope": "demo",
            "parent": self.parent,
            "max_tokens": 2,
            "public": True,
            "immutable": True,
            "weight_consent": True,
            "redacted": True,
        }

    def grant(self, **overrides):
        return approve(
            self.d, "model", "build", self.rev, "FOO = ", **(self.policy | overrides)
        )

    def record(self, g):
        return Repair("demo", 130, 1, (1, 2, 3), True, True, True, True, fact_grant=g)

    def test_context_is_insufficient(self):
        for flag in ("weight_consent", "public", "redacted", "immutable"):
            with self.assertRaises(PermissionError):
                self.grant(**{flag: 1})
        for change in ({"parent": "2" * 64}, {"scope": "other"}):
            with self.assertRaises(PermissionError):
                self.grant(**change)
        self.encode.assert_not_called()
        self.assertEqual(self.d._constants.live["FOO"], self.rev)

    def test_withdrawal(self):
        g = self.grant()
        r = self.record(g)
        key = self.d.collect(r)
        self.assertIn(key, self.d._pending)
        self.assertTrue(withdraw(self.d, g))
        self.assertFalse(withdraw(self.d, g))
        self.assertFalse(self.d._records or self.d._pending)
        self.assertIs(self.d._constants.live["FOO"], self.rev)
        with self.assertRaises(PermissionError):
            self.d._authorized(self.d._revision, [key])
        self.grant()
        with self.assertRaises(PermissionError):
            self.d.collect(r)

    def test_expiry(self):
        g = self.grant()
        self.assertEqual(g.task.expires, 130)
        key = self.d.collect(self.record(g))
        self.now.return_value = 130
        with self.assertRaises(PermissionError):
            self.d._authorized(self.d._revision, [key])
        self.assertFalse(self.d._fact_grants or self.d._pending or self.d._records)

    def test_revision(self):
        g = self.grant()
        self.d.collect(self.record(g))
        rows = tuple(replace(row, observed=98, value=8) for row in self.rows)
        for invalid in (
            self.rows,
            (rows[0], replace(rows[1], value=7)),
            (rows[0], rows[0]),
        ):
            with self.assertRaises(ValueError):
                self.d.update_constant("FOO", 1, invalid, scope="demo", approved=True)
        self.assertIn(g, self.d._fact_grants)
        self.d.update_constant("FOO", 1, rows, scope="demo", approved=True)
        self.assertFalse(self.d._fact_grants or self.d._records)
        with self.assertRaises(PermissionError):
            self.grant()

    def test_binding(self):
        g = self.grant()
        r = self.record(g)
        for changed in (
            replace(r, ids=(1, 3, 2)),
            replace(r, first=2),
            replace(r, expires=140),
            replace(r, fact_grant=replace(g)),
        ):
            with self.assertRaises(PermissionError):
                self.d.collect(changed)
        self.d.collect(r)
        self.d.revoke_constant("FOO", 1, scope="demo")
        self.assertFalse(self.d._records or self.d._fact_grants)

    def test_checker(self):
        g = self.grant()
        with patch("slie_cpp.fact_learning.prepare") as prepare:
            prepare_facts(
                self.d,
                "model",
                "build",
                (g,),
                parent=self.parent,
                reproduce=lambda *_: None,
                original_model="initial.gguf",
            )
            self.assertEqual(prepare.call_args.kwargs["original_model"], "initial.gguf")
            check = prepare.call_args.kwargs["check"]
        for raw in (b"7", b"seven\n", b"7.0\n", b"7#x\n", b"7\r\n", b"-1\n"):
            self.assertEqual(classify(check(g.task, raw)), "unproven")
        self.assertEqual(classify(check(g.task, b" 007\n")), "equivalent")
        self.assertIsNone(classify(check(g.task, b"8\n")))
        self.assertEqual(classify(IntegerVerdict(True, 2)), "unproven")

    def test_mode(self):
        g = self.grant()
        self.d.collect(self.record(g))
        self.d.configure("observe")
        self.assertFalse(self.d._fact_grants or self.d._records)

    def test_atomic_approval(self):
        from slie_cpp.fact_learning import approve_many

        lessons = ((self.rev, "First FOO ="), (self.rev, "Next FOO ="))

        def batch(rows):
            return approve_many(self.d, "model", "build", rows, **self.policy)

        for group in (lessons[:1] * 2, lessons[:1] + ((self.rev, "password=hidden"),)):
            with self.assertRaises(PermissionError):
                batch(group)
        self.encode.assert_not_called()
        for invalid in (b"1\n1 2 3\n4\n5 2 3\n", b"1\n1 2 3\n"):
            self.encode.return_value = invalid
            with self.assertRaises((ValueError, PermissionError)):
                batch(lessons)
            self.assertFalse(self.d._fact_grants)
        self.encode.reset_mock()
        self.encode.return_value = b"1\n1 2 3\n4\n4 2 3\n"
        grants = batch(lessons)
        self.encode.assert_called_once()
        self.assertEqual(
            [g.task.canonical for g in grants], [(1, 1, 2, 3), (1, 4, 2, 3)]
        )
        self.assertEqual(self.d._fact_grants, set(grants))

    def test_policy_changed_during_approval(self):
        from slie_cpp.fact_learning import approve_many

        def encode(*args):
            self.d.configure("observe")
            return b"1\n1 2 3\n4\n4 2 3\n"

        self.encode.side_effect = encode
        with self.assertRaises(PermissionError):
            approve_many(
                self.d,
                "model",
                "build",
                ((self.rev, "One"), (self.rev, "Two")),
                **self.policy,
            )
        self.assertFalse(self.d._fact_grants)
