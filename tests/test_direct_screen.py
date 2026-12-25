"""Host repair screening at the shared store boundary."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from unittest.mock import Mock

from slie_cpp.deployment import Deployment, Repair
from slie_cpp.secret_exclusion import excluded_bytes


class DirectScreen(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.d = Deployment(self.engine, "test", mode="auto")
        self.record = Repair(
            "test", 4_000_000_000, 2, (1, 2, 3), True, True, True, True
        )

    def test_boundaries(self):
        before = self.d.audit()
        for replay in (True, False):
            for prefix, target in [
                (b"password=fixture", b"x"),
                (b"x", b"api_key=fixture"),
                (b"access_to", b"ken=fixture"),
                (b"x", b"Bearer synthetic-only"),
                (b"ok", b""),
                (b"x", None),
                (b"x", b"a" * 65537),
            ]:
                self.engine.repair_bytes.side_effect = [prefix, target]
                with self.assertRaisesRegex(
                    PermissionError, "^public lesson excluded$"
                ):
                    self.d.collect(replace(self.record, replay_only=replay))
        self.assertFalse(self.d._records or self.d._pending)
        self.assertEqual(before, self.d.audit())
        self.assertFalse(excluded_bytes(b"word \xc3", b"\xa9"))

    def test_fail_closed(self):
        for engine in [object(), self.engine]:
            self.engine.repair_bytes.side_effect = RuntimeError("sensitive-fixture")
            d = Deployment(engine, "test", mode="auto")
            with self.assertRaisesRegex(
                PermissionError, "^repair decoding unavailable$"
            ):
                d.collect(self.record)
            self.assertFalse(d._records or d._pending)

    def test_policy_precedes_decoding(self):
        with self.assertRaises(PermissionError):
            self.d.collect(replace(self.record, consent=False))
        self.engine.repair_bytes.assert_not_called()

    def test_revocation_during_screen(self):
        started, release = Event(), Event()

        def decode(ids):
            started.set()
            if not release.wait(5):
                raise TimeoutError
            return b"safe"

        self.engine.repair_bytes.side_effect = decode
        with ThreadPoolExecutor(2) as pool:
            pending = pool.submit(self.d.collect, self.record)
            try:
                self.assertTrue(started.wait(2))
                pool.submit(self.d.configure, "observe").result(2)
            finally:
                release.set()
            with self.assertRaisesRegex(PermissionError, "stale repair"):
                pending.result(2)
        self.assertFalse(self.d._records or self.d._pending)
