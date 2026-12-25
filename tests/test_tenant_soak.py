"""Reconcile aggregate service counters against synthetic client observations."""

import unittest

from experiments.tenant_soak import reconcile, summary


class TenantAccounting(unittest.TestCase):
    def test_totals(self):
        stats = {
            "accepted": 4,
            "cancelled": 2,
            "rejected_tenant": 1,
            "rejected_dispatch": 2,
            "rejected": 3,
            "hits": 192,
            "reserved": 64,
            "resident": 64,
            "active": 0,
            "queued": 0,
            "pending_prefill": 0,
            "healthy": True,
            "peak_active": 3,
            "cancelled_queued": 0,
            "cancelled_prefill": 1,
            "cancelled_decode": 1,
        }

        def check(snapshot):
            reconcile(
                [{"hits": 0}, {"hits": 64}], {"tenant": 1, "dispatch": 2}, 2, snapshot
            )

        check(stats)
        for name in (
            "rejected_tenant",
            "rejected_dispatch",
            "rejected",
            "accepted",
            "hits",
            "cancelled",
            "active",
            "queued",
            "pending_prefill",
            "reserved",
            "resident",
            "cancelled_decode",
        ):
            with self.subTest(counter=name), self.assertRaises(RuntimeError):
                check({**stats, name: stats[name] + 1})

    def test_per_replica_drain(self):
        worker = dict(healthy=True, active=0, queued=0, pending_prefill=0,
                      reserved=64, resident=64, peak_active=2, accepted=1,
                      cancelled=0, hits=64, processed=5, batches=2)
        stats = dict(accepted=2, cancelled=0, rejected=0, rejected_tenant=0,
                     rejected_dispatch=0, hits=128, processed=10, batches=4,
                     reserved=128, resident=128, active=0, queued=0,
                     pending_prefill=0, cancelled_queued=0, cancelled_prefill=0,
                     cancelled_decode=0, workers=[worker, worker.copy()])

        def check():
            reconcile([{"hits": 64}] * 2, {"tenant": 0, "dispatch": 0}, 0, stats)

        check()
        for key in ("reserved", "resident", "hits", "processed", "batches"):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                stats["workers"][1] = {**worker, key: worker[key]+1}
                check()

    def test_latency(self):
        self.assertEqual(summary(range(100, 0, -1)), {"p50": 50, "p95": 95, "p99": 99})

    def test_idle_after_disconnect(self):
        from experiments.tenant_soak import verify_idle

        idle = dict(http_jobs=0, dispatch_pending=0, dispatch_running=0,
                    cancel_pending=0, buffered_events=0)
        snapshot = dict(cancelled_decode=8, workers=[idle.copy(), idle.copy()])
        verify_idle(snapshot, 8)
        with self.assertRaises(RuntimeError):
            verify_idle(snapshot, 9)
        for field in idle:
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                verify_idle(dict(cancelled_decode=8, workers=[idle, {**idle, field: 1}]), 8)

    def test_synthetic_workloads(self):
        from experiments.tenant_soak import USERS, workload

        for name in ("qwen", "stories"):
            prefix, prompts, hold, budget = workload(name)
            self.assertEqual(len(prompts), USERS + 2)
            self.assertEqual(len(set(prompts)), len(prompts))
            self.assertTrue(all(p.startswith(prefix) for p in prompts[:-1]))
            self.assertFalse(prompts[-1].startswith(prefix))
            self.assertTrue(hold.startswith(prefix))
            self.assertGreater(budget, 5)
        with self.assertRaises(RuntimeError):
            workload("unknown")
