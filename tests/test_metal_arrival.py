"""Check mixed-request measurement boundaries without a GPU."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from slie_cpp import Event

from benchmarks import metal_arrival as arrival


class MetalArrival(unittest.TestCase):
    def test_compare(self):
        event = Event(1, b"x", 2, 144, 1, None, 128, logits=(0.0,) * 32)
        self.assertEqual(arrival.check([replace(event, id=2)], [event]), 0)
        self.assertEqual(
            arrival.check([replace(event, logits=(0.25,) * 32)], [event]), 0.25
        )
        for bad in (
            [],
            [event, event],
            [replace(event, token=3)],
            [replace(event, piece=b"y")],
            [replace(event, cached_tokens=64)],
            [replace(event, prompt_tokens=143)],
            [replace(event, generated=2)],
            [replace(event, finish="stop")],
            [replace(event, logits=())],
            [replace(event, logits=(float("nan"),) * 32)],
        ):
            with self.assertRaises(RuntimeError):
                arrival.check(bad, [event])

    @patch.object(arrival.time, "sleep")
    def test_overlap(self, sleep):
        engine = SimpleNamespace(_lock=Mock(), tick=Mock())
        pool = Mock()
        engine._lock.locked.return_value = True
        pool.submit.return_value.result.return_value = []

        def measure():
            with patch.object(arrival, "CLOCK", side_effect=(1, 10, 50)):
                return arrival.overlap(engine, pool, lambda: 23)

        engine._tick_return_time = 40
        self.assertEqual(measure(), (23, 10, 40 / 1e6))
        for missed in (9, 10, 51):
            engine._tick_return_time = missed
            with self.assertRaisesRegex(RuntimeError, "in-flight"):
                measure()
        pool.submit.return_value.result.return_value = [object()]
        with self.assertRaisesRegex(RuntimeError, "unexpected first"):
            measure()
        engine._lock.locked.return_value = False
        pool.submit.return_value.done.return_value = True
        with self.assertRaisesRegex(RuntimeError, "start"):
            measure()

    def test_drain(self):
        engine = Mock()
        idle = {
            "reserved": 128,
            "resident": 128,
            "active": 0,
            "queued": 0,
            "pending_prefill": 0,
        }
        engine.stats.return_value = idle
        self.assertEqual(arrival.drained(engine), idle)
        for key, value in idle.items():
            engine.stats.return_value = {**idle, key: value + 1}
            with self.assertRaises(RuntimeError):
                arrival.drained(engine)
