import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from slie_cpp.evaluation.engine import sha
from slie_cpp.session_learning import (
    CodingRequest,
    SessionController,
    Verdict,
    assess_session,
)
from slie_cpp.string_compat import request


class SessionTests(unittest.TestCase):
    def session(self, **kw):
        return SessionController(
            SimpleNamespace(_checkpoint_path=bytes(Path(__file__))),
            scope="project",
            parent=sha(Path(__file__)),
            mode=kw.pop("mode", "assisted"),
            **kw,
        )

    def task(self, name, **kw):
        return CodingRequest(
            name,
            lambda x, s: Verdict(x == "ok", "failure"),
            kw.get("scope", "project"),
            kw.get("public", True),
        )

    def test_consent(self):
        for t in [
            self.task("x", public=False),
            self.task("x", scope="elsewhere"),
            self.task("password=test"),
        ]:
            with self.assertRaises(PermissionError):
                self.session().solve(t)

    @patch("slie_cpp.session_learning.complete", return_value="ok")
    def test_modes(self, generate):
        for mode in ("off", "observe"):
            c = self.session(mode=mode)
            c.solve(self.task("x"))
            self.assertEqual(c.finish(lambda *_: self.fail()), "disabled")
            self.assertFalse(c._buffer)

    @patch(
        "slie_cpp.session_learning.complete",
        side_effect=["ok", "ok", "bad", "ok", "bad"],
    )
    def test_bounded_verified_repair(self, generate):
        c = self.session(capacity=2)
        for key in ("a", "b", "c"):
            c.solve(self.task(key))
        rows = c.finish(lambda p, s, b: b)
        self.assertEqual(
            [(r.prompt, r.repair) for r in rows], [("b", False), ("c", True)]
        )
        self.assertFalse(c._buffer)
        with self.assertRaises(RuntimeError):
            c.finish(None)

    @patch("slie_cpp.session_learning.complete", return_value="bad")
    def test_no_verified_answer(self, generate):
        c = self.session(attempts=2)
        self.assertIsNone(c.solve(self.task("x"))[0])
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(c.finish(None), "no_verified_repair")

    @patch("slie_cpp.session_learning.complete", return_value="ok")
    def test_failed_confirmation(self, generate):
        c = self.session()
        t = CodingRequest(
            "x", lambda x, s: Verdict(s == "development"), "project", True
        )
        self.assertIsNone(c.solve(t)[0])
        self.assertFalse(c._buffer)

    def test_gate(self):
        before = {"a": False, "b": True, "c": False}
        for key in ("a", "b", "c", None):
            after = {name: name != key for name in before}
            outcome = assess_session(before, after, {"a"}, {"c"})
            self.assertEqual(
                outcome["decision"], "withhold" if key else "ready_for_review"
            )

    def test_check(self):
        check = request("removeprefix", "project").check
        for text in (
            "text.removeprefix(prefix)",
            "__import__('os')",
            "text[:-len(prefix)]",
            "text.replace(prefix,'',1)",
            "text if True else open('x')",
        ):
            self.assertFalse(check(text, "development").passed)
        self.assertFalse(
            request("casefold", "project").check("text.lower()", "confirmation").passed
        )
