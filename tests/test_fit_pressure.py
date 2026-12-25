from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp.pressure import FitPressure
from slie_cpp.quiet_deployment import QuietDeployment


class Replica:
    def shares_model(self, engine):
        return True

    def _submit(self, *args):
        return 1

    def tick(self):
        return [SimpleNamespace(id=1, finish=False)]

    def cancel(self, key):
        return True


class FitTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.opts = dict(quiet_ms=1000, max_gap_ms=60, max_pending=1)

    def test_boundaries(self):
        gate = FitPressure(**self.opts, clock=lambda: self.now)
        self.assertFalse(gate.ready())
        self.now = 10**9
        gate.observe(1, 60_000_000)
        self.assertTrue(gate.ready())
        gate.observe(1, 60_000_001)
        self.assertFalse(gate.ready())
        self.now += 999_999_999
        gate.observe(0, 0)
        self.assertFalse(gate.ready())
        self.now += 1
        self.assertTrue(gate.ready())
        gate.observe(2, 0)
        self.now += 10**10
        self.assertFalse(gate.ready())
        gate.observe(1, 0)
        self.assertFalse(gate.ready())
        self.now += 10**9
        self.assertTrue(gate.ready())

    def test_invalid(self):
        for name in self.opts:
            for value in (True, -1, 1.5, None):
                with self.assertRaises(ValueError):
                    FitPressure(**(self.opts | {name: value}))
        for name in ("quiet_ms", "max_gap_ms"):
            with self.assertRaises(ValueError):
                FitPressure(**(self.opts | {name: 0}))
        for args in [(-1, 0), (True, 0), (1, -1), (1, 1.5)]:
            with self.assertRaises(ValueError):
                FitPressure(**self.opts).observe(*args)

    def test_replica_pressure_and_cancellation(self):
        with patch("slie_cpp.quiet_deployment.monotonic_ns", side_effect=lambda: self.now):
            d = QuietDeployment(Replica(), "private", replicas=[Replica()], max_requests_at_fit=1,
                                max_gap_ms=60, quiet_ms=1000)
            self.now = 10**9
            a, b = d.workers
            a.submit("a")
            a.tick()
            self.assertFalse(d._fit_busy())
            b.submit("b")
            self.assertTrue(d._fit_busy())
            b.cancel(1)
            self.assertTrue(d._fit_busy())
            self.now += 10**9
            # A long gap is visible even before the next token arrives.
            self.assertTrue(d._fit_busy())
            a.tick()
            self.assertTrue(d._fit_busy())
            a.cancel(1)
            a.submit("reused id")
            self.now += 10**9
            a.tick()
            self.assertFalse(d._fit_busy())
            with patch.object(a.engine, "tick", side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    a.tick()
            self.assertEqual(d._dispatching, 0)
