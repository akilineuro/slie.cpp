"""An idle dispatcher must not retain completed request or response objects."""

import asyncio
import gc
import unittest
import weakref

from slie_cpp import BusyError, Event
from slie_cpp.server import Dispatcher


class Marker(str):
    pass


class Engine:
    def __init__(self, mode):
        self.mode = mode
        self.refs = {}

    def submit(self, prompt):
        self.refs["prompt"] = weakref.ref(prompt)
        if self.mode == "refuse":
            raise BusyError("full")
        return 7

    def stats(self):
        return {"active": 0}

    def tick(self):
        event = Event(
            7, b"synthetic", 1, 2, 1, "length" if self.mode == "finish" else None
        )
        self.refs["event"] = weakref.ref(event)
        return [event]

    def cancel(self, key):
        assert key == 7


class ReleaseTests(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, mode):
        engine = Engine(mode)
        dispatcher = Dispatcher(engine, 2)
        pump = asyncio.create_task(dispatcher.supervise())

        async def request():
            async with dispatcher.request({"prompt": Marker("synthetic")}, ()) as queue:
                engine.refs["job"] = weakref.ref(next(iter(dispatcher.jobs)))
                if mode == "stalled":
                    async with asyncio.timeout(3):
                        while not dispatcher.cancelled:
                            await asyncio.sleep(0.001)
                    self.assertIsNone(queue.get_nowait())
                    self.assertTrue(queue.empty())
                    self.assertEqual(dispatcher.cancelled, 1)
                else:
                    await queue.get()

        try:
            if mode == "refuse":
                with self.assertRaises(BusyError):
                    await request()
            else:
                await request()
            async with asyncio.timeout(3):
                while (
                    dispatcher.ready.is_set()
                    or dispatcher.running
                    or dispatcher.pending
                    or dispatcher.cancel_keys
                ):
                    await asyncio.sleep(0.001)
            await asyncio.sleep(0.02)
            gc.collect()
            self.assertFalse(dispatcher.jobs)
            self.assertFalse(pump.done())
            self.assertEqual([k for k, v in engine.refs.items() if v() is not None], [])
        finally:
            dispatcher.stopping = True
            dispatcher.ready.set()
            await asyncio.wait_for(pump, 3)

    async def test_finish(self):
        await self.exercise("finish")

    async def test_cancel(self):
        await self.exercise("cancel")

    async def test_refuse(self):
        await self.exercise("refuse")

    async def test_stalled_consumer(self):
        await self.exercise("stalled")
