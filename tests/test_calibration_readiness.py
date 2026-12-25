"""Exercise native preflight logic with deterministic synthetic captures."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from slie_cpp.calibration import Calibration, Continuation, _Response
from slie_cpp.calibration_readiness import readiness
from slie_cpp.evaluation.engine import sha


def complete(n, *, boundary=False):
    return _Response(
        (7,) * n,
        (b"secret",) * (n - 1) + (b"\n",),
        "length" if boundary else None,
        True,
    )


class Readiness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name) / "original"
        base.write_bytes(b"original")
        self.parent = (base, sha(base))
        self.bank = Calibration(
            base, ("one", "two"), "public", continuation=Continuation(6, "line")
        )
        self.auth = Mock()
        self.rows = {
            "plain": [complete(1), complete(2)],
            "cached": [complete(3), complete(4)],
        }
        self.rows["header"] = self.rows["cached"]
        for method in ("encode", "capture"):
            p = patch.object(Calibration, method, autospec=True)
            setattr(self, method, p.start())
            self.addCleanup(p.stop)
        self.encode.return_value = (
            (1,) * 64,
            (2,),
            (3,),
            (1,) * 64 + (2,),
            (1,) * 64 + (3,),
        )
        self.capture.return_value = self.rows

    def measure(self, **kwargs):
        return readiness(
            self.bank,
            Path("."),
            self.parent[1],
            kwargs.pop("parent", self.parent),
            generation=1,
            authorize=self.auth,
            **kwargs,
        )

    def test_maximum_across_contexts_revalidated(self):
        edge = [complete(3), complete(4, boundary=True)]
        self.capture.side_effect = [
            self.rows,
            {**self.rows, "cached": edge, "header": edge},
        ]
        result = self.measure()
        self.assertEqual(
            [
                call.args[0].continuation.max_tokens
                for call in self.capture.call_args_list
            ],
            [6, 4],
        )
        self.assertEqual(result["recommended_tokens"], 4)
        self.assertTrue(result["confirmation"]["passed"])
        self.assertNotEqual(
            result["measurement"]["inputs"], result["confirmation"]["inputs"]
        )
        self.assertEqual(self.bank.continuation.max_tokens, 6)
        self.assertNotIn("secret", json.dumps(result))

    def test_policy_floor(self):
        self.capture.return_value = {k: [complete(1)] * 2 for k in self.rows}
        self.assertEqual(self.measure()["recommended_tokens"], 2)

    def test_cutoff_does_not_shrink_bank(self):
        self.rows["plain"][0] = replace(
            complete(6), stopped=False, finish="length", pieces=(b"x",) * 6
        )
        result = self.measure()
        self.assertEqual(result["problems"], ["incomplete"])
        self.assertEqual(result["lengths"]["parent"]["plain"], [None, 2])
        self.assertIsNone(result["confirmation"])
        self.assertIsNone(result["recommended_tokens"])
        self.capture.assert_called_once()

    def test_incompatible_parent(self):
        parent = self.bank.original.with_name("different")
        parent.write_bytes(b"changed")
        self.capture.side_effect = [
            self.rows,
            {**self.rows, "plain": [complete(3), complete(2)]},
        ]
        result = self.measure(parent=(parent, sha(parent)))
        self.assertEqual(result["problems"], ["reference_conflict"])
        self.assertIsNone(result["recommended_tokens"])

    def test_cache_disagreement(self):
        self.rows["header"] = [complete(1), complete(4)]
        result = self.measure()
        self.assertEqual(result["problems"], ["cache_mismatch"])
        self.assertIsNone(result["recommended_tokens"])

    def test_different_bytes_despite_passing_confirmation(self):
        changed = replace(complete(2), pieces=(b"changed", b"\n"))
        self.capture.side_effect = [
            self.rows,
            {**self.rows, "plain": [complete(1), changed]},
        ]
        result = self.measure()
        self.assertTrue(result["confirmation"]["passed"])
        self.assertEqual(result["problems"], ["unstable_responses"])
        self.assertIsNone(result["recommended_tokens"])

    def test_failed_confirmation(self):
        self.capture.side_effect = [
            self.rows,
            {**self.rows, "header": [complete(1), complete(4)]},
        ]
        result = self.measure()
        self.assertIn("preflight_failed", result["problems"])
        self.assertIsNone(result["recommended_tokens"])

    def test_revoked_between_passes(self):
        def authorize():
            if self.capture.called:
                raise PermissionError("revoked")

        self.auth.side_effect = authorize
        with self.assertRaisesRegex(PermissionError, "revoked"):
            self.measure()
        self.capture.assert_called_once()

    def test_changed_source(self):
        def change(*args, **kwargs):
            self.bank.original.write_bytes(b"different")
            return self.rows

        self.capture.side_effect = change
        with self.assertRaisesRegex(PermissionError, "checkpoint changed"):
            self.measure()

    def test_no_implicit_authority_or_unbounded_policy(self):
        self.auth = None
        with self.assertRaises(ValueError):
            self.measure()
        self.auth = Mock()
        self.bank = replace(self.bank, continuation=None)
        with self.assertRaises(ValueError):
            self.measure()
        self.encode.assert_not_called()
