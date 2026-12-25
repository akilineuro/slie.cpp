import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.dashboard import Monitor, percentile, worker_totals
from slie_cpp.server import create_app, _worker_app
from slie_cpp.deployment import Deployment


class Engine:
    def stats(self):
        return dict(active=2, capacity=16, queued=1, hits=9, password="private-content")


class Dashboard(unittest.IsolatedAsyncioTestCase):
    async def test_default(self):
        async with TestClient(TestServer(create_app(Engine()))) as client:
            for path in ("/dashboard", "/dashboard/data"):
                self.assertEqual((await client.get(path)).status, 404)

    async def test_local_read_only(self):
        app = _worker_app([Engine(), Engine()], "model", 8, dashboard=True)
        async with TestClient(TestServer(app)) as client:
            for path in ("/dashboard", "/dashboard/data"):
                response = await client.get(path)
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                self.assertNotIn("private-content", await response.text())
                self.assertEqual((await client.post(path)).status, 405)
                for headers in ({"Host": "example.org"}, {"Sec-Fetch-Site": "cross-site"},
                                {"X-Forwarded-For": "127.0.0.1"}):
                    self.assertEqual((await client.get(path, headers=headers)).status, 403)
            data = await response.json()
            self.assertEqual(data["total"]["active"], 4)
            self.assertEqual(data["total"]["capacity"], 32)
            self.assertIsNone(data["total"]["first_ms"])
            self.assertIsNone(data["deployment"])
            self.assertEqual(data["history"][-1][4:6], [None, None])

    def test_incomplete_replica_stats(self):
        rows = [
            dict(accepted=4, cancelled=1, hits=64, active=1, reserved=64,
                 bytes_per_token=2048, peak_active=3),
            dict(accepted=2, cancelled=1),
        ]
        overload = dict(rejected_tenant=2, rejected_dispatch=1)
        total = worker_totals(rows, overload)
        self.assertEqual(total, dict(accepted=6, cancelled=2, rejected=3, **overload))
        self.assertNotIn("reserved_mib", total)

    async def test_replica_metrics_total(self):
        class Replica:
            def __init__(self, cost):
                self.cost = cost

            def stats(self):
                return dict(active=1, reserved=64, hits=32, bytes_per_token=self.cost,
                            peak_batch=7, peak_active=4, processed=19)

        app = _worker_app([Replica(128), Replica(256)], "model", 3)
        async with TestClient(TestServer(app)) as client:
            data = await (await client.get("/metrics")).json()
            total = data["total"]
            self.assertTrue(total["healthy"])
            self.assertEqual(total["processed"], 38)
            self.assertEqual(total["hits"], 64)
            self.assertEqual(total["reserved_mib"], 64 * 384 / (1 << 20))
            self.assertEqual(total["limit"], 6)
            self.assertEqual(total["rejected"], 0)
            self.assertNotIn("bytes_per_token", total)
            self.assertNotIn("peak_batch", total)
            self.assertNotIn("peak_active", total)

    async def test_cache_payload_by_worker(self):
        class Sized(Engine):
            def __init__(self, width):
                self.width = width

            def stats(self):
                return dict(super().stats(), bytes_per_token=self.width, reserved=8, resident=4)

        app = _worker_app([Sized(6144), Sized(24576)], "mixed", 8, dashboard=True)
        async with TestClient(TestServer(app)) as client:
            data = await (await client.get("/dashboard/data")).json()
            total = data["total"]
            self.assertEqual(total["capacity_mib"], 480/1024)
            self.assertEqual(data["history"][-1][4:], [240/1024, 120/1024, None, None])

    def test_no_purge_or_secrets(self):
        d = Deployment(Engine(), "private-scope")
        for i in range(150):
            d.configure("observe", paused=bool(i%2))
        with patch.object(d, "_purge", side_effect=AssertionError):
            state = d.monitor_snapshot()
            self.assertEqual(len(state["audit"]), 128)
            self.assertNotIn("private", json.dumps(state))

    def test_bounded_percentile(self):
        m = Monitor()
        with patch("slie_cpp.dashboard.time.monotonic", return_value=301):
            for i in range(300):
                m.record(i, 1, "stop")
        self.assertEqual(m.completed, 300)
        self.assertEqual(len(m.end), 256)
        self.assertEqual(percentile(m.first), 245000)
