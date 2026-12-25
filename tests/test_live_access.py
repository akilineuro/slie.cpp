"""Cancellation and snapshot consistency during trusted host replacement."""

import asyncio
import unittest
from unittest.mock import Mock, patch

from aiohttp import ClientError, web
from aiohttp.test_utils import TestClient, TestServer
from slie_cpp.access import BearerAccess, LiveBearerAccess, Principal, admission, issue
from slie_cpp.server import Dispatcher, Job


class Rotation(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.keys = [
            issue(Principal("a", "one")),
            issue(Principal("b", "two")),
            issue(Principal("ops", "watch", "operator")),
        ]
        self.records = [row for _, row in self.keys]
        self.access = LiveBearerAccess(self.records)
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.exited = asyncio.Event()

        async def handler(request):
            if "hold" in request.query:
                self.entered.set()
                try:
                    await self.release.wait()
                finally:
                    self.exited.set()
            return web.Response(text="ok")

        app = web.Application(middlewares=[admission(self.access, 1)])
        app.router.add_post("/v1/completions", handler)
        app.router.add_get("/metrics", handler)
        self.client = TestClient(TestServer(app, handler_cancellation=True))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def request(self, i, hold=False):
        method, path = ("GET", "/metrics") if i == 2 else ("POST", "/v1/completions")
        async with self.client.request(
            method,
            path + ("?hold" if hold else ""),
            headers={"Authorization": "Bearer " + self.keys[i][0]},
        ) as res:
            return res.status

    async def test_preserve_requests_and_caps(self):
        task = asyncio.create_task(self.request(0, True))
        await asyncio.wait_for(self.entered.wait(), 2)
        with self.assertRaises(TypeError):
            self.access.replace(None)
        self.assertEqual(self.access.replace(BearerAccess(self.records[:1])), 0)
        self.assertEqual(await self.request(0), 429)
        self.assertEqual(await self.request(1), 401)
        self.release.set()
        self.assertEqual(await task, 200)
        self.assertFalse(self.access._requests)

    async def test_reassignment(self):
        task = asyncio.create_task(self.request(0, True))
        await asyncio.wait_for(self.entered.wait(), 2)
        changed = BearerAccess(
            [dict(self.records[0], user="changed"), *self.records[1:]]
        )
        self.assertEqual(self.access.replace(changed), 1)
        self.assertEqual(self.access.replace(changed), 0)
        with self.assertRaises(ClientError):
            await task
        await asyncio.wait_for(self.exited.wait(), 2)
        self.assertEqual(await self.request(0), 200)
        self.assertEqual(await self.request(1), 200)
        self.assertFalse(self.access._requests)

    async def test_revoked_operator(self):
        task = asyncio.create_task(self.request(2, True))
        await asyncio.wait_for(self.entered.wait(), 2)
        self.assertEqual(self.access.replace(BearerAccess(self.records[:2])), 1)
        try:
            status = await task
        except ClientError:
            pass
        else:
            self.assertEqual(status, 401)
        await asyncio.wait_for(self.exited.wait(), 2)
        self.assertEqual(await self.request(2), 401)
        self.assertFalse(self.access._requests)

    async def test_different_loop_denied(self):
        self.assertEqual(await self.request(0), 200)

        async def other():
            self.access.replace(BearerAccess(self.records[1:]))

        with self.assertRaisesRegex(RuntimeError, "serving event loop"):
            await asyncio.to_thread(asyncio.run, other())
        self.assertEqual(await self.request(0), 200)

    async def test_cancel_before_handler_finally(self):
        engine = Mock()
        engine.stats.return_value = {}
        dispatcher = Dispatcher(engine, 1)
        job = Job({}, asyncio.get_running_loop().create_future())
        dispatcher.pending[job] = None

        async def inline(fn, *args):
            if fn == dispatcher._submit_and_snapshot:
                job.accepted.cancel()
                return 7, {}
            return fn(*args)

        with patch("slie_cpp.server.asyncio.to_thread", inline):
            await dispatcher._cycle()
        engine.cancel.assert_called_once_with(7)
        self.assertFalse(dispatcher.running or dispatcher.pending)
        self.assertEqual(dispatcher.cancelled, 1)
