"""Replica policy invariants, independent of native model availability."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys
from threading import Barrier
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Event
from slie_cpp.deployment import BASE, Candidate, Deployment, Evidence, Repair


class ReplicaPolicy(unittest.TestCase):
    def setUp(self):
        self.a, self.b = Mock(), Mock()
        for engine, handles in ((self.a, [3, 5]), (self.b, [12, 13])):
            engine.repair_bytes.return_value = b"fixture"
            engine._stage.side_effect = handles
            engine._submit.side_effect = range(1, 10)
            engine.stats.return_value = {}
            engine.tick.return_value = []
        self.d = Deployment(self.a, "test", shared=True, replicas=[self.b], min_canaries=1)
        self.left, self.right = self.d.workers
        self.repair = Repair("test", 4_000_000_000, 1, (1, 2), True, True, True, True, True)

    def issue(self, letter="a"):
        self.d.configure("assisted")
        key = self.d.collect(replace(self.repair, ids=(1, ord(letter))))
        digest, parent = letter * 64, self.d.stats()["version"]
        candidate = Candidate(Path("fixture"), digest, parent, "test", self.d._revision, (key,))
        self.d._issued[digest] = candidate
        return candidate, Evidence(digest, parent, "test", self.repair.expires, 6, 2, .1,
                                   10, 0, 0., 10., 1024, True, True, 2, 1, 0, 0)

    def test_identity_and_permission(self):
        for replica in (self.a, self.b):
            self.a.shares_model.return_value = False
            with self.assertRaises(ValueError):
                Deployment(self.a, "test", replicas=[replica])
        with self.assertRaises(PermissionError):
            self.d.collect(self.repair)
        self.d.configure("assisted")
        with self.assertRaises(PermissionError):
            self.d.collect(replace(self.repair, shared_consent=False))
        with self.assertRaises(PermissionError):
            self.d.stage(*self.issue())
        self.a._stage.assert_not_called()

    def test_revoke_during_stage(self):
        c, e = self.issue()
        def revoke(*args):
            self.d.forget(c.sources[0])
            return 12
        self.b._stage.side_effect = revoke
        with self.assertRaises(PermissionError):
            self.d.stage(c, e, approved=True)
        self.a._retire.assert_called_once_with(3)
        self.b._retire.assert_called_once_with(12)
        self.assertFalse(self.d.stats()["canary"])

    def test_isolated_ids_and_concurrent_execution(self):
        barrier = Barrier(2)
        for w in self.d.workers:
            self.assertEqual(w.submit("x"), 1)
            w.engine.tick.side_effect = lambda: (barrier.wait(timeout=3), [])[1]
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda w: w.tick(), self.d.workers))
        self.left.cancel(1)
        self.assertTrue(self.d._fit_busy())
        self.right.cancel(1)
        self.assertFalse(self.d._fit_busy())

    def test_quarantine(self):
        self.d.stage(*self.issue(), approved=True)
        self.right._failed()
        self.assertFalse(self.d.stats()["canary"])
        self.assertTrue(self.d._fit_busy())
        with self.assertRaises(RuntimeError):
            self.right.submit("x")
        with self.assertRaises(RuntimeError):
            self.d.stage(*self.issue("b"), approved=True)
        self.left.submit("x")
        self.a._submit.assert_called_once_with(0, "x")

    def test_joint_promotion_and_fallback(self):
        parent = BASE
        for letter in ("a", "b"):
            self.d.stage(*self.issue(letter), approved=True)
            for worker in self.d.workers:
                self.assertEqual(self.d.stats()["version"], parent)
                key = worker.submit("x")
                worker.engine.tick.return_value = [Event(key, b"x", 1, 1, 1, "length")]
                worker.tick()
            parent = letter * 64
            self.assertEqual(self.d.stats()["version"], parent)
        self.d.incident("a" * 64)
        self.assertEqual(self.d.stats()["version"], parent)
        key = self.right.submit("slow")
        self.right.requests[key] = (self.right.requests[key][0], -100)
        self.b.tick.return_value = []
        self.right.tick()
        self.assertEqual(self.d.stats()["version"], "a" * 64)
        for w, handle in zip(self.d.workers, (3, 12)):
            w.submit("retry")
            w.engine._submit.assert_called_with(handle, "retry")

    def test_scoped_replica_rollback_preserves_prior_contracts(self):
        from unittest.mock import patch
        from slie_cpp.deployment import ScopedEvidence
        from slie_cpp.locality import ContractScope
        first = 'def f(a, b):\n    """Sum."""\n    return'
        second = first.replace("Sum", "Product")

        def finish(worker, prompt, handle):
            key = worker.submit(prompt)
            worker.engine._submit.assert_called_with(handle, prompt)
            worker.engine.tick.return_value = [Event(key, b"x", 1, 1, 1, "length")]
            worker.tick()

        for letter, prompt, handles in (("a", first, (3, 12)), ("b", second, (5, 13))):
            c, evidence = self.issue(letter)
            contracts = ContractScope.from_prompts("1"*64, c.digest, "test", [prompt])
            scoped = ScopedEvidence(**vars(evidence), contracts=contracts)
            with patch("slie_cpp.deployment._verify_contract_model"):
                self.d.stage(c, scoped, approved=True)
            for w,h in zip(self.d.workers, handles):
                finish(w, "other", 0)
                self.assertEqual(w.counter, 0)
                finish(w, prompt, h)
            self.assertEqual(self.d.stats()["version"], c.digest)
        finish(self.left, first, 0)
        finish(self.right, second, 13)
        self.d.incident("b"*64)
        finish(self.left, first, 3)
        finish(self.right, second, 0)
        self.d.select_base()
        self.assertFalse(self.d._contracts)
        finish(self.left, first, 0)
