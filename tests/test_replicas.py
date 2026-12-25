import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import BusyError
from slie_cpp.server import Dispatcher, ReplicaRouter, local_engines, _worker_app


def fixture():
    return Dispatcher(SimpleNamespace(stats=lambda: {"reserved":64}), 2)


class ReplicaTests(unittest.TestCase):
    def test_order_and_capacity(self):
        a,b = fixture(),fixture()
        router = ReplicaRouter([a,b])
        self.assertEqual([router.select() for _ in range(4)], [a,b,a,b])
        a.stats["reserved"] = 128
        self.assertIs(router.select(), b)
        b.jobs.add(object())
        self.assertIs(router.select(), a)
        a.jobs.update([object(),object()])
        self.assertIs(router.select(), b)
        b.jobs.add(object())
        with self.assertRaises(BusyError):
            router.select()
        a.failed = True
        b.stopping = True
        with self.assertRaisesRegex(RuntimeError,"healthy"):
            router.select()

    def test_rotation_across_capacity_changes(self):
        workers = [fixture() for _ in range(7)]
        router = ReplicaRouter(workers)
        workers[0].failed = True
        workers[3].stopping = True
        workers[5].jobs.update([object(),object()])
        for i in (1,2,4,6,1):
            self.assertIs(router.select(),workers[i])
        workers[3].stopping = False
        workers[5].jobs.clear()
        workers[0].failed = False
        for i in (2,3,4,5,6,0,1):
            self.assertIs(router.select(),workers[i])

    def test_prompt_cost(self):
        a, b = fixture(), fixture()
        with self.assertRaisesRegex(ValueError, "rebuild"):
            ReplicaRouter([a,b], 64)
        for weight in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                ReplicaRouter([a,b], weight)
        a.stats["pending_prefill"] = 130
        b.stats["pending_prefill"] = 0
        a.limit = b.limit = 3
        a.jobs.add(object())
        b.jobs.update([object(), object()])
        self.assertIs(ReplicaRouter([a,b]).select(), a)
        router = ReplicaRouter([a,b], 64)
        self.assertIs(router.select(), b)
        a.stats["pending_prefill"] = 64
        self.assertIs(router.select(), a)
        a.stats["pending_prefill"] = 130
        b.jobs.add(object())
        self.assertIs(router.select(), a)
        b.jobs.clear()
        b.failed = True
        self.assertIs(router.select(), a)

    def test_invalid_workers(self):
        worker = fixture().engine
        for group,cap in [([],1),([worker,worker],1),([worker],0)]:
            with self.assertRaises(ValueError):
                _worker_app(group,"test",cap)
        for count in (True,0,-1,1.2):
            with self.assertRaises(ValueError), local_engines("unused",count):
                self.fail("invalid replica count accepted")

    def test_startup_cleanup(self):
        for failure in ("model replacement","second worker failure"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                file = Path(tmp)/"model"
                file.write_bytes(b"first")
                live = set()
                class Fake:
                    def __init__(self,path):
                        if live:
                            if failure=="second worker failure":
                                raise RuntimeError("second worker failure")
                            replacement=path.with_suffix(".new")
                            replacement.write_bytes(b"second")
                            replacement.replace(path)
                    def replica(self):
                        return Fake(file)
                    def __enter__(self):
                        live.add(self)
                        return self
                    def __exit__(self,*args):
                        live.remove(self)
                with patch("slie_cpp.server.Engine",Fake), self.assertRaises(RuntimeError):
                    with local_engines(file,2):
                        self.fail("unexpected startup")
                self.assertFalse(live)
