"""Operator state machine and injected faults. No GPU required."""
import asyncio
from aiohttp.test_utils import TestClient, TestServer
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from threading import Event
import unittest
from unittest.mock import patch

from slie_cpp.access import BearerAccess, Principal, issue
from slie_cpp.checkpoints import CheckpointPair
from slie_cpp.deployment import Deployment, Repair
from slie_cpp.server import _worker_app, create_app


class Fake:
    def __init__(self, path, **config):
        self.jobs = set()
        self.closed = False
        self.fail = False
        cpu = config.get("backend", "cpu") == "cpu"
        self.layout = SimpleNamespace(
            cpu_q8=cpu and config.get("q8", True),
            cpu_fp32_kv=cpu and config.get("kv_format", "fp32") == "fp32",
        )

    def repair_bytes(self, ids):
        return b"fixture"

    def answer_bytes(self, ids):
        return b"answer"

    def model_layout(self):
        return self.layout

    def shares_model(self, engine):
        return False

    def shared_public_tokens(self, engine):
        return 0

    def submit(self, *args, **kwargs):
        self.jobs.add(1)
        return 1

    def tick(self):
        if self.fail:
            raise RuntimeError('injected')
        return []

    def cancel(self, key):
        self.jobs.remove(key)
        return True

    def stats(self):
        return {'active':len(self.jobs)}

    def close(self):
        self.closed = True


class Handoff(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.a, self.b = [Path(folder.name)/n for n in ('a','b')]
        self.a.write_bytes(b'original')
        self.b.write_bytes(b'fixture')
        self.first, self.second = [sha256(f.read_bytes()).hexdigest() for f in (self.a,self.b)]
        mock = patch('slie_cpp.checkpoints.Engine', Fake)
        mock.start()
        self.addCleanup(mock.stop)
        self.p = CheckpointPair(self.a)
        self.addCleanup(self.p.close)

    def switch(self, review):
        self.p.activate(parent=self.first, candidate=self.second, review=review)

    def test_switch_during_repair_screening(self):
        d = Deployment(self.p, "test", mode="manual")
        record = Repair("test", 4_000_000_000, 1, (1, 2), True, True, True, True)
        commit = d._prepare_collection(record)
        self.p.stage(self.b, expected=self.second)
        self.switch(lambda *_: True)
        self.p.rollback(candidate=self.second)
        with self.assertRaisesRegex(PermissionError, "stale repair"):
            commit()
        self.assertFalse(d._records)

    def test_fact_parent_at_approval_and_collection(self):
        from slie_cpp.fact_learning import approve
        from slie_cpp.knowledge import Observation
        d = Deployment(self.p, "test", mode="auto", constant_schema={"FOO": ("registry", "tally")})
        rev = d.update_constant("FOO", 0, tuple(
            Observation(src, 7, 100, 4_000_000_000) for src in ("registry", "tally")
        ), scope="test", approved=True)
        def grant(prompt):
            return approve(d, self.a, ".", rev, prompt, scope="test", parent=self.first,
                           max_tokens=2, public=True, immutable=True, redacted=True, weight_consent=True)
        with patch("slie_cpp.fact_learning._run", return_value=b"1\n1 2 3\n") as tokenizer:
            g = grant("FOO =")
            record = Repair("test", g.task.expires, 1, (1, 2, 3), True, True, True, True, fact_grant=g)
            self.p.stage(self.b, expected=self.second)
            self.switch(lambda *_: True)
            with self.subTest("grant against inactive checkpoint"), self.assertRaises(PermissionError):
                grant("Read FOO =")
            with self.subTest("stale collection"), self.assertRaises(PermissionError):
                d.collect(record)
            self.assertFalse(d._records or d._pending)
            self.assertEqual(tokenizer.call_count, 1)
            self.p.rollback(candidate=self.second)
            with self.subTest("switch inside tokenizer"):
                self.p.retire(digest=self.second)
                self.p.stage(self.b, expected=self.second)
                def switch(*_):
                    self.switch(lambda *_: True)
                    self.p.rollback(candidate=self.second)
                    return b"4\n4 2 3\n"
                tokenizer.side_effect = switch
                with self.assertRaises(PermissionError):
                    grant("Value of FOO =")
                self.assertEqual(d._fact_grants, {g})
            self.assertIn(d.collect(record), d._pending)

    def test_reverified_fact_needs_live_grant_on_new_parent(self):
        from dataclasses import replace
        from slie_cpp.fact_learning import approve, withdraw
        from slie_cpp.knowledge import Observation
        d = Deployment(self.p, "test", mode="auto", max_records=2,
                       constant_schema={"FOO": ("registry", "tally")})
        rev = d.update_constant("FOO", 0, tuple(
            Observation(src, 7, 100, 4_000_000_000) for src in ("registry", "tally")
        ), scope="test", approved=True)
        def issue(path):
            with patch("slie_cpp.fact_learning._run", return_value=b"1\n1 2 3\n"):
                return approve(d, path, ".", rev, "FOO =", scope="test",
                               parent=self.p.active_digest, max_tokens=2, public=True,
                               immutable=True, redacted=True, weight_consent=True)
        g = issue(self.a)
        record = Repair("test", g.task.expires, 1, (1, 2, 3), True, True, True, True, fact_grant=g)
        key = d.collect(record)
        self.p.stage(self.b, expected=self.second)
        self.switch(lambda *_: True)
        with self.assertRaises(PermissionError):
            d._prepare_collection(record, verified_parent=self.second)()
        with self.assertRaises(PermissionError):
            d._prepare_collection(replace(record, fact_grant=None), verified_parent=self.second)()
        self.assertEqual(d._records[key].checkpoint_parent, self.first)
        fresh = issue(self.b)
        with self.assertRaises(PermissionError):
            issue(self.b)
        updated = replace(record, fact_grant=fresh, replay_only=True)
        self.assertEqual(d._prepare_collection(updated, verified_parent=self.second)(), key)
        self.assertNotIn(key, d._pending)
        self.assertTrue(withdraw(d,g))
        self.assertIs(d._records[key].fact_grant, fresh)
        self.assertEqual(d._records[key].checkpoint_parent, self.second)
        self.assertTrue(withdraw(d,fresh))
        self.assertNotIn(key,d._records)

    def test_authenticated_serving_only(self):
        access = BearerAccess([issue(Principal("tenant", "user"))[1]])
        with self.assertRaises(ValueError):
            create_app(self.p, access=access)
        with self.assertRaises(ValueError):
            CheckpointPair(self.a, shared_serving=1)
        with CheckpointPair(self.a, shared_serving=True) as shared:
            create_app(shared, access=access, tenant_limit=1)
            with self.assertRaises(ValueError):
                create_app(shared)
            with self.assertRaises(ValueError):
                Deployment(shared, "private")
            for key in ("write_observer", "retry_monitor", "research", "learning"):
                with self.assertRaises(ValueError):
                    _worker_app([shared], "test", 1, access=access, **{key: object()})
            with self.assertRaises(ValueError):
                _worker_app([shared, self.p], "test", 1, access=access)
            shared.stage(self.b, expected=self.second)
            with self.assertRaises(PermissionError):
                shared.activate(parent=self.first, candidate=self.second)
            self.assertEqual(shared.active_digest, self.first)

        class Wrapper(CheckpointPair):
            pass

        with Wrapper(self.a, shared_serving=True) as wrapped:
            with self.assertRaises(ValueError):
                create_app(wrapped, access=access)

    def test_operator_health_tracks_checkpoint_failure_and_recovery(self):
        token, record = issue(Principal("ops", "monitor", "operator"))
        user, credential = issue(Principal("tenant", "user"))
        headers = {"Authorization": "Bearer " + token}

        async def exercise(pair):
            pair.stage(self.b, expected=self.second)
            pair.activate(parent=self.first, candidate=self.second, review=lambda *_: True)
            pair._live.failed = True
            app = create_app(pair, access=BearerAccess([record, credential]), dashboard=True)
            async with TestClient(TestServer(app)) as client:
                async with client.post("/v1/completions",
                        headers={"Authorization": "Bearer " + user},
                        json={"model": "qwen", "prompt": "synthetic"}) as response:
                    self.assertEqual(response.status, 503)
                async def check(healthy):
                    async with client.get("/metrics", headers=headers) as response:
                        snapshot = await response.json()
                        self.assertEqual(snapshot["checkpoint_failed"], not healthy)
                        self.assertEqual(snapshot["healthy"], healthy)
                    async with asyncio.timeout(4):
                        while True:
                            async with client.get("/dashboard/data", headers=headers) as response:
                                data = await response.json()
                            if data["total"]["failed"] == int(not healthy):
                                break
                            await asyncio.sleep(0.05)
                await check(False)
                pair.rollback(candidate=self.second)
                await check(True)

        with CheckpointPair(self.a, shared_serving=True) as pair:
            asyncio.run(exercise(pair))

    def test_counts_survive_both_retirement_directions(self):
        self.p.stage(self.b, expected=self.second)
        self.p._live.engine.stats = lambda: dict(
            active=0, hits=64, reserved=64, cancelled_decode=2
        )
        self.p._other.engine.stats = lambda: dict(
            active=0, hits=128, reserved=64, cancelled_decode=1
        )
        self.switch(lambda *_: True)
        self.assertEqual(self.p.stats()["hits"], 192)
        self.assertEqual(self.p.stats()["reserved"], 128)
        self.p.retire(digest=self.first)
        self.assertEqual(self.p.stats()["hits"], 192)
        self.assertEqual(self.p.stats()["reserved"], 64)
        self.p.stage(self.a, expected=self.first)
        self.p._other.engine.stats = lambda: dict(
            active=0, hits=64, reserved=64, cancelled_decode=1
        )
        self.p.activate(
            parent=self.second, candidate=self.first, review=lambda *_: True
        )
        self.p.rollback(candidate=self.first)
        self.p.retire(digest=self.first)
        self.assertEqual(self.p.stats()["hits"], 256)
        self.assertEqual(self.p.stats()["cancelled_decode"], 4)
        self.assertEqual(self.p.stats()["reserved"], 64)

    def test_digests(self):
        with self.assertRaises(ValueError):
            self.p.stage(self.b,expected='0'*64)
        with self.assertRaises(RuntimeError):
            self.p.stage(self.a,expected=self.first)
        self.assertEqual(self.p.stats()['checkpoint_state'],'single')

    def test_review_and_stale_ids(self):
        self.p.stage(self.b,expected=self.second)
        with self.assertRaises(RuntimeError):
            self.p.stage(self.b,expected=self.second)
        with self.assertRaises(RuntimeError):
            self.p.activate(parent=self.second,candidate=self.first,review=lambda *_:True)
        for result in (False,1,None,'approved'):
            with self.assertRaises(PermissionError):
                self.switch(lambda *_:result)
        with self.assertRaises(ZeroDivisionError):
            self.switch(lambda *_:1/0)
        self.assertEqual(self.p.active_digest,self.first)
        self.p.retire(digest=self.second)

    def test_nonblocking_review(self):
        self.p.stage(self.b,expected=self.second)
        started, resume = Event(), Event()
        def slow(*args):
            started.set()
            return resume.wait(5)
        with ThreadPoolExecutor(2) as pool:
            op=pool.submit(self.switch,slow)
            try:
                self.assertTrue(started.wait(2))
                key=pool.submit(self.p.submit,'old').result(timeout=2)
                self.assertEqual(self.p.active_digest,self.first)
            finally:
                resume.set()
            op.result(timeout=2)
        with self.assertRaises(RuntimeError):
            self.p.retire(digest=self.first)
        self.assertTrue(self.p.cancel(key))
        self.p.retire(digest=self.first)
        with self.assertRaises(RuntimeError):
            self.p.rollback(candidate=self.second)

    def test_failed_candidate_tick(self):
        self.p.stage(self.b,expected=self.second)
        survivor=self.p.submit('old')
        self.switch(lambda *_:True)
        failed=self.p.submit('new')
        self.p._live.engine.fail=True
        with self.assertRaisesRegex(RuntimeError,'checkpoint inference failed') as error:
            self.p.tick()
        self.assertEqual(self.p.active_digest,self.first)
        self.assertEqual(self.p.stats()['checkpoint_rollbacks'],1)
        self.assertEqual(error.exception.failed,(failed,))
        self.assertEqual(self.p.stats()['active'],1)
        self.assertTrue(self.p.cancel(survivor))
        self.assertEqual(self.p.stats()['pinned_requests'],0)
        self.p.retire(digest=self.second)
        self.assertTrue(self.p.cancel(self.p.submit('restored')))

    def test_shutdown(self):
        self.p.stage(self.b,expected=self.second)
        a,b=self.p._live.engine,self.p._other.engine
        self.p.close()
        self.p.close()
        self.assertTrue(a.closed and b.closed)
        with self.assertRaises(RuntimeError):
            self.p.submit('closed')
