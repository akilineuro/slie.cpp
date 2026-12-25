import asyncio
import threading
import unittest

from slie_cpp import Event, BusyError
from slie_cpp.server import Dispatcher


class Worker:
    def __init__(self):
        self.home = threading.get_ident()
        self.snapshots = []
        self.cancelled = []
        self.fail_snapshot = False

    def submit(self, prompt):
        if prompt == "busy":
            raise BusyError("full")
        return 7

    def stats(self):
        self.snapshots.append(threading.get_ident())
        if self.fail_snapshot:
            raise RuntimeError("broken stats")
        return dict(reserved=64, sequence=len(self.snapshots))

    def tick(self):
        return [Event(7,b"hello!",1,3,1,None)]

    def cancel(self, key):
        self.cancelled.append(key)


class SnapshotTests(unittest.IsolatedAsyncioTestCase):
    async def test_submit_tick_and_stop_snapshots(self):
        worker = Worker()
        dispatcher = Dispatcher(worker, 2)
        task = asyncio.create_task(dispatcher.supervise())
        try:
            with self.assertRaises(BusyError):
                async with dispatcher.request(dict(prompt="busy"), ()):
                    self.fail("unexpected acceptance")
            async with dispatcher.request(dict(prompt="ok"), (b"!",)) as events:
                event = await asyncio.wait_for(events.get(), 2)
                self.assertEqual((event.piece,event.finish), (b"hello","stop"))
                self.assertEqual(worker.cancelled, [7])
                self.assertGreaterEqual(dispatcher.stats["sequence"], 4)
        finally:
            dispatcher.stopping = True
            dispatcher.ready.set()
            await asyncio.wait_for(task, 2)
        self.assertFalse(dispatcher.failed)
        self.assertNotIn(worker.home,worker.snapshots[1:])

    async def test_snapshot_failure_cancels_unregistered_key(self):
        worker = Worker()
        dispatcher = Dispatcher(worker, 2)
        worker.fail_snapshot = True
        with self.assertLogs("slie_cpp.server", level="ERROR"):
            task = asyncio.create_task(dispatcher.supervise())
            with self.assertRaisesRegex(RuntimeError,"unavailable"):
                async with dispatcher.request(dict(prompt="ok"), ()):
                    self.fail("unexpected acceptance")
            await asyncio.wait_for(task, 2)
        self.assertTrue(dispatcher.failed)
        self.assertEqual(worker.cancelled,[7])
        self.assertFalse(dispatcher.running)

    async def test_waiting_cancellation_releases_capacity_in_order(self):
        worker = Worker()
        order = []

        def reject(prompt):
            order.append(prompt)
            raise BusyError("full")

        worker.submit = reject
        dispatcher = Dispatcher(worker, 4)

        async def request(prompt):
            with self.assertRaises(BusyError):
                async with dispatcher.request(dict(prompt=prompt), ()):
                    self.fail("unexpected acceptance")

        waiting = [asyncio.create_task(request(i)) for i in range(4)]
        await asyncio.sleep(0)
        await request(4)
        waiting[1].cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting.pop(1)
        waiting.append(asyncio.create_task(request(5)))
        await asyncio.sleep(0)
        self.assertEqual(len(dispatcher.pending), 4)
        task = asyncio.create_task(dispatcher.supervise())
        try:
            await asyncio.wait_for(asyncio.gather(*waiting), 2)
            self.assertEqual(order, [0, 2, 3, 5])
            self.assertFalse(dispatcher.pending)
            self.assertFalse(dispatcher.jobs)
        finally:
            dispatcher.stopping = True
            dispatcher.ready.set()
            await asyncio.wait_for(task, 2)

    async def test_shutdown_mid_submit_releases_native_keys_and_waiters(self):
        worker = Worker()
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        resume = threading.Event()

        def submit(prompt):
            if prompt == 2:
                loop.call_soon_threadsafe(entered.set)
                if not resume.wait(5):
                    raise RuntimeError("submit timeout")
            return prompt

        worker.submit = submit
        dispatcher = Dispatcher(worker, 3)

        async def request(i):
            if i == 1:
                async with dispatcher.request(dict(prompt=i), ()) as events:
                    self.assertIsNone(await events.get())
            else:
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    async with dispatcher.request(dict(prompt=i), ()):
                        self.fail("accepted during shutdown")

        requests = [asyncio.create_task(request(i)) for i in (1,2)]
        pump = asyncio.create_task(dispatcher.supervise())
        try:
            await asyncio.wait_for(entered.wait(), 2)
            requests.append(asyncio.create_task(request(3)))
            await asyncio.sleep(0)
            self.assertEqual(len(dispatcher.pending), 1)
        finally:
            dispatcher.stopping = True
            dispatcher.ready.set()
            resume.set()
        await asyncio.wait_for(asyncio.gather(pump,*requests), 2)
        self.assertCountEqual(worker.cancelled, [1,2])
        self.assertFalse(dispatcher.failed or dispatcher.running or dispatcher.pending or dispatcher.jobs)
        self.assertEqual(dispatcher.cancelled, 2)

    async def test_grouped_disconnects_leave_survivors(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        dispatcher = Dispatcher(Worker(), 12)
        class NoScan(dict):
            def items(self):
                raise AssertionError("scanned queued requests")
            def __iter__(self):
                raise AssertionError("scanned queued requests")
        dispatcher.running = NoScan({i:SimpleNamespace(key=i,cancelled=False) for i in range(12)})
        for i in range(12):
            if i%3:
                dispatcher._mark_cancelled(dispatcher.running[i])
                dispatcher._mark_cancelled(dispatcher.running[i])
        with patch.object(asyncio, "to_thread", wraps=asyncio.to_thread) as offload:
            await dispatcher._drain_cancelled()
            await dispatcher._drain_cancelled()
            self.assertEqual(offload.await_count, 1)
        self.assertEqual(list(dispatcher.running.keys()), [0,3,6,9])
        self.assertFalse(dispatcher.cancel_keys)
        self.assertEqual(dispatcher.cancelled, 8)
        self.assertEqual(dispatcher.engine.cancelled, [1,2,4,5,7,8,10,11])

    async def test_disconnect_during_final_tick_does_not_cancel_finished_key(self):
        worker = Worker()
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        resume = threading.Event()

        def tick():
            loop.call_soon_threadsafe(entered.set)
            if not resume.wait(5):
                raise RuntimeError("tick timeout")
            return [Event(7,b"done",1,3,1,"length")]

        worker.tick = tick
        dispatcher = Dispatcher(worker, 1)

        async def consume():
            async with dispatcher.request(dict(prompt="a"), ()) as events:
                await events.get()

        pump = asyncio.create_task(dispatcher.supervise())
        handler = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(entered.wait(),2)
            handler.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await handler
            self.assertEqual(list(dispatcher.cancel_keys), [7])
        finally:
            dispatcher.stopping = True
            dispatcher.ready.set()
            resume.set()
            await asyncio.wait_for(pump, 2)
        self.assertFalse(worker.cancelled or dispatcher.cancel_keys or dispatcher.running)
        self.assertFalse(dispatcher.failed)

    async def test_disconnect_during_other_submit_is_drained_before_tick(self):
        worker = Worker()
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        resume = threading.Event()
        observed = []

        def submit(prompt):
            if prompt == 2:
                loop.call_soon_threadsafe(entered.set)
                if not resume.wait(5):
                    raise RuntimeError("submit timeout")
            return prompt

        def tick():
            observed.append(list(worker.cancelled))
            return [Event(2,b"done",1,3,1,"length")] if len(observed)==1 else []

        worker.submit,worker.tick = submit,tick
        dispatcher = Dispatcher(worker,2)

        async def consume(i):
            async with dispatcher.request(dict(prompt=i), ()) as events:
                return await events.get()

        first,second = (asyncio.create_task(consume(i)) for i in (1,2))
        pump = asyncio.create_task(dispatcher.supervise())
        try:
            await asyncio.wait_for(entered.wait(),2)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            resume.set()
            event = await asyncio.wait_for(second,2)
            self.assertEqual(event.id,2)
        finally:
            resume.set()
            dispatcher.stopping = True
            dispatcher.ready.set()
            await asyncio.wait_for(pump,2)
        self.assertEqual(observed,[[1]])
        self.assertEqual(worker.cancelled,[1])
        self.assertFalse(dispatcher.failed)
