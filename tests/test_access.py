"""HTTP access checks with synthetic identities and no model."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from slie_cpp.access import BearerAccess, IDENTITY, Principal, admission, issue, private_response
from slie_cpp.server import create_app


class Configuration(unittest.TestCase):
    def test_policy(self):
        token, row = issue(Principal("one", "alice"))
        self.assertNotIn(token, json.dumps(row))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"keys.json"
            path.write_text(json.dumps([row]))
            self.assertIsInstance(BearerAccess.load(path), BearerAccess)
            path.write_text('[{"user":"a","user":"b"}]')
            with self.assertRaises(ValueError):
                BearerAccess.load(path)
        for records in ([], [row,row], [dict(row, role="unknown")], [dict(row, tenant="")],
                        [dict(row, sha256=token)], [dict(row, user_id="a")]):
            with self.assertRaises(ValueError):
                BearerAccess(records)
        with self.assertRaises(ValueError):
            create_app(object(), access=BearerAccess([row]))
        with self.assertRaises(ValueError):
            create_app(object(), tenant_limit=2)
        with self.assertRaises(ValueError):
            admission(BearerAccess([row]), 0)


class Access(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        pairs = [issue(Principal("t1","alice")),issue(Principal("t1","bob")),
                 issue(Principal("t2","alice")),issue(Principal("ops","owner","operator"))]
        self.headers = [{"Authorization":"Bearer "+k} for k,_ in pairs]
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.identities = []

        async def handler(request):
            actor = request[IDENTITY]
            self.identities.append((actor.tenant,actor.user))
            if request.query.get("hold"):
                self.started.set()
                try:
                    await self.release.wait()
                finally:
                    self.finished.set()
            if request.query.get("fail"):
                raise web.HTTPBadRequest()
            return web.Response(text="ok")

        self.overload = {"rejected_tenant": 0}
        app = web.Application(middlewares=[admission(BearerAccess([v for _,v in pairs]),1,overload=self.overload)])
        app.on_response_prepare.append(private_response)
        app.router.add_post("/v1/completions",handler)
        app.router.add_post("/v1/chat/completions",handler)
        for route in ("/metrics","/dashboard","/dashboard/data","/v1/models","/future"):
            app.router.add_get(route,handler)
        self.client = TestClient(TestServer(app,handler_cancellation=True))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_roles_and_identity(self):
        h=self.headers
        first=list(h[0].items())
        for headers in ({},{"Authorization":"Bearer "+"A"*43},{"Authorization":"Basic example"},
                        first+first,first+list(h[1].items()),{"X-Tenant":"t2"}):
            async with self.client.post("/v1/completions",headers=headers) as r:
                self.assertEqual(r.status,401)
                self.assertIn("Bearer",r.headers["WWW-Authenticate"])
                self.assertNotIn(h[0]['Authorization'],await r.text())
        self.assertFalse(self.identities)
        for route in ("/metrics","/dashboard","/dashboard/data"):
            self.assertEqual((await self.client.get(route,headers=h[0])).status,403)
            self.assertEqual((await self.client.get(route,headers=h[3])).status,200)
        self.assertEqual((await self.client.post("/v1/chat/completions",headers=h[3])).status,403)
        self.assertEqual((await self.client.get("/future",headers=h[3])).status,403)
        async with self.client.get("/v1/models",headers={**h[0],"X-Tenant":"t2","X-User":"bob"}) as res:
            self.assertEqual(res.status,200)
            self.assertIn("no-store",res.headers["Cache-Control"])
        self.assertEqual(self.identities[-1],("t1","alice"))

    async def test_tenant_capacity_and_cleanup(self):
        a,b,c,_=self.headers
        path="/v1/completions"
        task=asyncio.create_task(self.client.post(path+"?hold=1",headers=a))
        try:
            await asyncio.wait_for(self.started.wait(),2)
            for headers in [a,{**b,"X-Tenant":"t2"}]:
                self.assertEqual((await self.client.post("/v1/chat/completions",headers=headers)).status,429)
            self.assertEqual((await self.client.post(path,headers=c)).status,200)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(self.finished.wait(),2)
        self.assertEqual((await self.client.post(path+"?fail=1",headers=b)).status,400)
        self.assertEqual((await self.client.post(path,headers=a)).status,200)
        self.assertEqual(self.overload, {"rejected_tenant": 2})
