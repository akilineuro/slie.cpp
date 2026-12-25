import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from aiohttp.test_utils import TestClient,TestServer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.retry_monitor import RetryMonitor
from slie_cpp.retries import Attempt,Result
from slie_cpp.server import create_app


class Engine:
    def stats(self):
        return dict(active=0)


def attempt(i):
    return Attempt(b"private test text",(47123,47124),10,0,i*1000000,(i+1)*1000000)


class RetryMetrics(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.m = RetryMonitor()
        self.one = Result(0,attempt(0),None,False,1500000)
        self.two = Result(1,attempt(0),attempt(1),False,2500000)
        self.three = Result(2,attempt(0),attempt(2),True,3500000,(attempt(1),))

    def test_consistency_and_limit(self):
        self.assertIsNone(self.m.snapshot()["ready_ms"])
        for result in (None,replace(self.one,accepted=True),replace(self.one,previous_retries=(attempt(1),)),
                       replace(self.two,ready_ns=0),replace(self.three,retry=attempt(1))):
            with self.assertRaises(ValueError):
                self.m.record(result)
        self.assertEqual(self.m.snapshot()["completed"],0)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.m.record,[self.one,self.two,self.three]*120))
        self.assertEqual(self.m.snapshot(),dict(completed=360,retried=240,extra_attempts=360,
                         repaired=120,extra_tokens=720,samples=256,ready_ms=3.5))

    async def test_local(self):
        with self.assertRaises(ValueError):
            create_app(Engine(),retry_monitor=self.m)
        with self.assertRaises(ValueError):
            create_app(Engine(),dashboard=True,retry_monitor=object())
        async with TestClient(TestServer(create_app(Engine(),dashboard=True))) as client:
            self.assertNotIn("verified_retries",await (await client.get("/dashboard/data")).json())
        async with TestClient(TestServer(create_app(Engine(),dashboard=True,retry_monitor=self.m))) as client:
            self.m.record(self.three)
            for _ in range(30):
                data = await (await client.get("/dashboard/data")).json()
                if data["verified_retries"]["completed"]:
                    break
                await asyncio.sleep(.1)
            self.assertEqual(data["verified_retries"],self.m.snapshot())
            self.assertNotIn("private test text",json.dumps(data))
            self.assertNotIn("47123",json.dumps(data["verified_retries"]))
