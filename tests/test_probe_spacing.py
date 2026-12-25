"""Deterministic deadline and progress checks using a simulated native scheduler."""
import sys
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import BusyError, Event
from slie_cpp.deployment import BASE, Candidate, Deployment, Evidence, QualityProbe, Repair


def engine():
    worker = Mock()
    worker.repair_bytes.return_value = b"fixture"
    worker._stage.return_value = 4
    worker._submit.side_effect = iter(range(1,100))
    worker.stats.return_value = {}
    worker.tick.return_value = []
    return worker


def done(key):
    return Event(key,b"x",1,1,1,"length")


class SpacingTests(unittest.TestCase):
    def setUp(self):
        self.clock = 0
        clock = patch("slie_cpp.deployment.time.monotonic_ns",side_effect=lambda:self.clock)
        clock.start()
        self.addCleanup(clock.stop)
        self.native = engine()

    def create(self,spacing=2,replicas=(),interval=None,limit=None,batch=1,probes=None,prefill=None,pace=0):
        d = Deployment(self.native,"test",mode="auto",quality_every=1,min_canaries=1,
                       quality_decode_interval=pace,quality_prefill_limit=prefill,quality_batch_size=batch,
                       quality_probes=probes or (QualityProbe("a",1,b"x"),QualityProbe("b",1,b"x")),
                       quality_spacing_ticks=spacing,quality_timeout_ms=50,replicas=replicas,quality_interval_ms=interval,
                       quality_admission_limit=limit)
        expires = 4_000_000_000
        key = d.collect(Repair("test",expires,1,(1,2),True,True,True,True))
        self.c = Candidate(Path("fixture"),"e"*64,BASE,"test",0,(key,))
        d._issued[self.c.digest] = self.c
        d.stage(self.c,Evidence(self.c.digest,BASE,"test",expires,6,2,.1,10,0,0.,
                                10.,1024,True,True,2,1,0,0))
        return d

    def tick(self,d,*events):
        self.native.tick.return_value = list(events)
        return d.tick()

    def periodic(self,spacing=2):
        d = self.create(spacing)
        # Keep a base request in flight during preflight, canary and live probes.
        self.assertEqual(d.submit("long"),1)
        self.assertFalse(self.tick(d,done(2)))
        self.assertFalse(self.tick(d,done(3)))
        self.assertTrue(d.stats()["canary"])
        self.tick(d,done(d.submit("canary")))
        self.assertEqual(d.stats()["version"],self.c.digest)
        self.tick(d,done(d.submit("live")))
        self.assertEqual(self.native._submit.call_count,6)
        self.assertFalse(self.tick(d,done(6)))
        return d

    def test_only_periodic_checks_wait(self):
        d = self.periodic()
        self.assertEqual(self.native._submit.call_count,6)
        self.tick(d)
        self.assertEqual(self.native._submit.call_count,6)
        self.tick(d)
        self.assertEqual(self.native._submit.call_count,7)
        self.assertFalse(self.tick(d,done(7)))
        self.assertEqual(d.stats()["quality_passed"],2)

    def test_no_wait_by_default_or_when_idle(self):
        for spacing in (0,11):
            self.native = engine()
            d = self.periodic(spacing)
            if spacing:
                d.cancel(1)
                self.tick(d)
            self.assertEqual(self.native._submit.call_count,7)

    def test_overdue_live_suite_rolls_back_before_new_admission(self):
        d = self.periodic()
        self.clock = 49_999_999
        pinned = d.submit("just in time")
        self.assertEqual(self.native._submit.call_args.args[0],4)
        self.clock += 1
        d.submit("later")
        self.assertEqual(self.native._submit.call_args.args[0],0)
        self.assertEqual(d.audit()[-1][3],"quality-timeout")
        self.assertEqual(d.stats()["quality_failed"],1)
        self.assertEqual(self.tick(d,done(pinned)),[done(pinned)])

    def test_inflight_result_arrives_after_deadline(self):
        d = self.create()
        def slow():
            self.clock = 50_000_000
            return [done(1)]
        self.native.tick.side_effect = slow
        self.assertFalse(d.tick())
        self.assertFalse(d.stats()["canary"])
        self.assertEqual(d.stats()["rollbacks"],1)
        self.assertFalse(d.stats()["quality_pending"])

    def test_shutdown_cannot_renew_deadline(self):
        d = self.create()
        d.tick()
        self.clock = 45_000_000
        d._suspend_quality_checks()
        self.clock = 55_000_000
        d.tick()
        self.assertEqual(d.stats()["rollbacks"],1)
        self.assertEqual(self.native._submit.call_count,1)

    def test_busy_replicas_expire_once(self):
        replica = engine()
        d = self.create(replicas=(replica,))
        self.native._submit.side_effect = BusyError("full")
        d.tick()
        d.workers[1].tick()
        self.clock = 51_000_000
        d.tick()
        self.assertEqual(d.stats()["rollbacks"],1)
        self.assertEqual(d.stats()["quality_failed"],1)
        replica.cancel.assert_called_once_with(1)
        self.assertFalse(d.stats()["quality_pending"])

    def test_settings(self):
        for spacing,timeout in ((True,50),(-1,5),(1,None),(1,False),(0,0),(0,1.5)):
            with self.assertRaises(ValueError):
                Deployment(self.native,"test",quality_spacing_ticks=spacing,quality_timeout_ms=timeout)

    def promote(self,replicas=(),limit=None,batch=1):
        d = self.create(replicas=replicas,interval=10,limit=limit,batch=batch)
        for w in d.workers:
            for i in (1,2):
                w.engine.tick.return_value = [done(i)]
                self.assertEqual(w.tick(),[])
        self.assertIsNone(d._quality_due_ns)
        for w in d.workers:
            key = w.submit("canary")
            w.engine.tick.return_value = [done(key)]
            w.tick()
            w.engine.tick.return_value = []
        self.assertEqual(d.stats()["version"],self.c.digest)
        return d

    def test_interval_and_rearm_across_replicas(self):
        d = self.promote((engine(),))
        self.clock = 9_999_999
        self.assertFalse(d.stats()["quality_pending"])
        self.clock += 1
        self.assertTrue(d.stats()["quality_pending"])
        self.assertEqual(len(d._checks),2)
        for i,w in enumerate(d.workers):
            self.clock += 12_000_000
            self.assertIsNone(d._quality_due_ns)
            for key in (4,5):
                w.engine.tick.return_value = [done(key)]
                self.assertEqual(w.tick(),[])
            self.assertEqual(len(d._checks),1-i)
        self.assertEqual(d._quality_due_ns,self.clock+10_000_000)
        d.select_base()
        self.clock += 20_000_000
        self.assertFalse(d.stats()["quality_pending"])
        self.assertIsNone(d._quality_due_ns)

    def test_count_supersedes_timer_and_no_duplicate(self):
        d = self.promote()
        self.clock = 7_000_000
        self.tick(d,done(d.submit("live")))
        self.assertTrue(d.stats()["quality_pending"])
        self.assertIsNone(d._quality_due_ns)
        self.clock = 10_000_000
        self.tick(d,done(5))
        self.tick(d,done(6))
        self.assertEqual(d._quality_due_ns,20_000_000)
        self.assertFalse(d.stats()["quality_pending"])
        self.clock = 20_000_000
        self.tick(d)
        self.assertTrue(d.stats()["quality_pending"])
        self.clock += 50_000_000
        self.assertEqual(d.stats()["version"],BASE)
        self.assertIsNone(d._quality_due_ns)
        self.assertEqual(d.audit()[-1][3],"quality-timeout")

    def test_interval_configuration(self):
        for interval,timeout,probes in [(False,50,True),(1.1,50,True),(0,50,True),
                                        (1,None,True),(1,50,False),(2**63,50,True)]:
            with self.assertRaises(ValueError):
                Deployment(self.native,"test",quality_interval_ms=interval,quality_timeout_ms=timeout,
                           quality_probes=(QualityProbe("a",1,b"x"),) if probes else ())

    def test_admission_window_across_workers(self):
        d = self.promote((engine(),),limit=2)
        left,right = d.workers
        first = left.submit("one")
        self.assertTrue(left.requests[first][0])
        self.assertTrue(left.cancel(first))
        self.assertFalse(d.stats()["quality_pending"])
        second = right.submit("two")
        self.assertTrue(right.requests[second][0])
        self.assertTrue(d.stats()["quality_pending"])
        self.assertEqual(left.requests[left.submit("overflow")][0],0)
        self.assertEqual(d.stats()["quality_budget_used"],2)
        self.assertEqual(d.stats()["quality_diverted"],1)
        for worker,keys in [(left,(6,7)),(right,(5,6))]:
            for key in keys:
                worker.engine.tick.return_value = [done(key)]
                self.assertEqual(worker.tick(),[])
                if key == keys[0]:
                    worker.engine.tick.return_value = []
                    for _ in range(2):
                        self.assertEqual(worker.tick(),[])
            if worker is left:
                self.assertEqual(left.requests[left.submit("still waiting")][0],0)
        self.assertFalse(d.stats()["quality_pending"])
        self.assertEqual(d.stats()["quality_budget_used"],0)
        self.assertEqual(d.stats()["quality_diverted"],2)
        self.assertTrue(left.requests[left.submit("renewed")][0])
        stats = d.stats()
        self.assertEqual(stats["quality_eligible"],5)
        self.assertEqual([(w["worker_quality_eligible"],w["worker_quality_diverted"])
                          for w in stats["workers"]],[(4,2),(1,0)])
        self.assertEqual(right.stats()["quality_eligible"],5)
        self.assertEqual(right.stats()["worker_quality_eligible"],1)

    def test_capacity_failure_does_not_consume_allowance(self):
        d = self.promote(limit=1)
        self.native._submit.side_effect = [BusyError("full"),4,BusyError("full"),5]
        with self.assertRaises(BusyError):
            d.submit("failed")
        self.assertEqual(d.stats()["quality_budget_used"],0)
        d.submit("last")
        with self.assertRaises(BusyError):
            d.submit("failed overflow")
        self.assertEqual(d.stats()["quality_diverted"],0)
        self.assertEqual(d.stats()["quality_eligible"],1)
        self.clock = 50_000_000
        d.submit("after timeout")
        self.assertEqual(d.stats()["quality_eligible"],1)
        self.assertEqual(self.native._submit.call_args.args[0],0)
        self.assertEqual(d.stats()["quality_diverted"],0)
        self.assertEqual(d.stats()["quality_budget_used"],0)

    def test_limit_during_timer_does_not_restart_checks(self):
        d = self.promote(limit=1)
        self.clock = 10_000_000
        self.tick(d)
        check, = d._checks.values()
        self.clock += 1_000_000
        d.submit("last")
        d.submit("overflow")
        self.assertIs(check,next(iter(d._checks.values())))
        self.assertEqual(check.deadline_ns,60_000_000)
        self.assertEqual(d.stats()["quality_diverted"],1)

    def test_limit_settings(self):
        for limit,timeout,probes in [(0,1,True),(False,1,True),(1.1,1,True),
                                     (1,None,True),(1,1,False)]:
            with self.assertRaises(ValueError):
                Deployment(self.native,"test",quality_admission_limit=limit,quality_timeout_ms=timeout,
                           quality_probes=(QualityProbe("a",1,b"x"),) if probes else ())

    def test_restored_adapter_waits_for_fresh_checks(self):
        d = self.promote(limit=2)
        self.native._stage.return_value = 9
        next_c = Candidate(Path("second"),"b"*64,self.c.digest,"test",d._revision,self.c.sources)
        d._issued[next_c.digest] = next_c
        d.stage(next_c,Evidence(next_c.digest,self.c.digest,"test",4_000_000_000,6,2,.1,
                                10,0,0.,10.,1024,True,True,2,1,0,0))
        self.tick(d,done(4))
        self.tick(d,done(5))
        self.tick(d,done(d.submit("canary")))
        self.assertEqual(d.stats()["version"],next_c.digest)
        d.incident(next_c.digest)
        self.assertEqual(d.stats()["version"],self.c.digest)
        self.assertEqual(d.stats()["quality_budget_used"],2)
        pinned = d.submit("while restoring")
        self.assertEqual(self.native._submit.call_args.args[0],0)
        self.tick(d,done(8))
        self.tick(d,done(9))
        self.assertEqual(d.stats()["quality_budget_used"],0)
        d.submit("rechecked")
        self.assertEqual(self.native._submit.call_args.args[0],4)
        self.assertEqual(d.workers[0].requests[pinned][0],0)

    def test_outside_scope_and_special_do_not_count_as_diversions(self):
        from slie_cpp.locality import ContractScope
        d = self.promote(limit=1)
        inside = 'def f(a, b):\n    """Return the sum of the two integers."""\n    return'
        version,digest = d._active
        d._contracts[version] = ContractScope.from_prompts("a"*64,digest,"test",[inside])
        worker, = d.workers
        self.assertEqual(worker.requests[d.submit("other")][0],0)
        self.assertEqual(worker.requests[d.submit(inside)][0],version)
        self.assertEqual(worker.requests[d.submit(inside,special=True)][0],0)
        self.assertEqual(worker.requests[d.submit("other")][0],0)
        self.assertEqual(d.stats()["quality_diverted"],0)
        self.assertEqual(worker.requests[d.submit(inside)][0],0)
        self.assertEqual(d.stats()["quality_diverted"],1)
        self.assertEqual(d.stats()["quality_eligible"],2)
        self.assertEqual(d.stats()["worker_quality_eligible"],2)
        self.assertEqual(d.stats()["worker_quality_diverted"],1)

    def test_batch_settings(self):
        for batch in (0,-1,True,65,1.5):
            with self.assertRaises(ValueError):
                Deployment(self.native,"test",quality_batch_size=batch)

    def test_independent_matches_out_of_order_and_refill(self):
        probes = [QualityProbe("a",3,b"ab",alternatives=(b"ac",)),
                  QualityProbe("b",3,b"xy"),QualityProbe("c",3,b"z\n",first_line=True)]
        d = self.create(batch=2,probes=probes)
        def piece(key,text,end=None):
            return Event(key,text,1,1,1,end)
        self.assertEqual(self.tick(d,piece(2,b"x"),piece(1,b"a")),[])
        self.assertFalse(d.cancel(2))
        self.assertEqual(self.tick(d,piece(2,b"y","length")),[])
        self.assertEqual(self.native._submit.call_count,3)
        self.assertEqual(self.tick(d,piece(3,b"z\n")),[])
        self.native.cancel.assert_called_once_with(3)
        self.assertFalse(d.stats()["canary"])
        self.assertEqual(self.tick(d,piece(1,b"c","length")),[])
        self.assertTrue(d.stats()["canary"])
        self.assertEqual(d.stats()["quality_passed"],1)

    def test_mismatch_hides_late_siblings_and_preserves_client(self):
        d = self.create(batch=2)
        client = d.submit("public")
        bad = Event(3,b"bad",1,1,1,"length")
        self.assertEqual(self.tick(d,bad,done(client),done(2)),[done(client)])
        self.assertEqual(d.stats()["rollbacks"],1)
        self.assertEqual(d.stats()["quality_passed"],0)
        self.assertEqual({c.args[0] for c in self.native.cancel.call_args_list},{2,3})

    def test_partial_admission_and_restart(self):
        d = self.create(batch=2)
        self.native._submit.side_effect = [1,BusyError("full"),2,3,4]
        self.tick(d)
        self.assertEqual(self.native._submit.call_count,3)
        d._suspend_quality_checks()
        self.assertEqual({c.args[0] for c in self.native.cancel.call_args_list},{1,2})
        self.assertEqual(self.tick(d,done(4),done(3)),[])
        self.assertEqual([c.args[1] for c in self.native._submit.call_args_list],list("abbab"))
        self.assertTrue(d.stats()["canary"])

    def test_bad_second_admission_cancels_partial_batch(self):
        d = self.create(batch=2)
        self.native._submit.side_effect = [1,ValueError("invalid")]
        self.tick(d)
        self.native.cancel.assert_called_once_with(1)
        self.assertEqual(d.audit()[-1][3],"quality-admission")

    def test_quarantine_last_pending_worker_renews_survivor(self):
        d = self.promote((engine(),),limit=1,batch=2)
        left,right = d.workers
        left.submit("last")
        right.tick()
        self.tick(d,done(6),done(5))
        self.assertTrue(d.stats()["quality_pending"])
        self.assertEqual(d.stats()["quality_budget_used"],1)
        right._failed()
        self.assertEqual({c.args[0] for c in right.engine.cancel.call_args_list},{4,5})
        self.assertFalse(d.stats()["quality_pending"])
        self.assertEqual(d.stats()["quality_budget_used"],0)
        self.assertTrue(left.requests[left.submit("fresh")][0])

    def test_spacing_after_last_member_only(self):
        d = self.create(batch=2,probes=[QualityProbe(p,1,b"x") for p in "abc"])
        d.submit("long")
        self.tick(d,done(2),done(3))
        self.tick(d,done(4))
        self.tick(d,done(d.submit("canary")))
        self.tick(d,done(d.submit("active")))
        self.assertEqual(self.native._submit.call_count,8)
        self.tick(d,done(8))
        self.assertEqual(self.native._submit.call_count,8)
        self.tick(d,done(7))
        self.tick(d)
        self.assertEqual(self.native._submit.call_count,8)
        self.tick(d)
        self.assertEqual(self.native._submit.call_count,9)
        self.tick(d,done(9))
        self.assertEqual(d.stats()["quality_passed"],2)

    def test_timeout_cancels_every_running_check(self):
        d = self.create(batch=2)
        self.tick(d)
        self.clock = 50_000_000
        self.assertEqual(d.stats()["quality_failed"],1)
        self.assertEqual({c.args[0] for c in self.native.cancel.call_args_list},{1,2})
        self.assertFalse(d.stats()["quality_pending"])

    def test_prefill_settings(self):
        for value in (0,-1,True,1.5,65):
            with self.assertRaises(ValueError):
                Deployment(self.native,"test",quality_prefill_limit=value)

    def test_waiting_clients_reduce_new_private_prompts(self):
        probes = [QualityProbe(p,3,b"x") for p in "abcd"]
        d = self.create(batch=4,probes=probes,prefill=3)
        clients = [d.submit("public") for _ in range(3)]
        self.tick(d)
        suite, = d._checks.values()
        self.assertEqual(set(suite.running),{4})
        # Even an empty token piece starts decoding and releases a prompt slot.
        self.assertEqual(self.tick(d,Event(4,b"",1,1,1,None)),[])
        self.tick(d)
        self.assertEqual(set(suite.running),{4,5})
        self.assertEqual(self.tick(d,done(1),done(2)),[done(1),done(2)])
        self.tick(d)
        self.assertEqual(set(suite.running),{4,5,6})
        self.assertEqual(self.tick(d,done(clients[2])),[done(3)])
        self.tick(d)
        self.assertEqual(set(suite.running),{4,5,6,7})
        self.assertFalse(self.tick(d,done(7),done(6),done(5),done(4)))
        self.assertTrue(d.stats()["canary"])

    def test_new_waiters_do_not_cancel_inflight_prefill(self):
        d = self.create(batch=3,prefill=2,probes=[QualityProbe(p,2,b"x") for p in "abc"])
        self.tick(d)
        client = d.submit("public")
        self.tick(d,done(1))
        self.assertEqual(self.native._submit.call_count,3)
        self.native.cancel.assert_not_called()
        self.tick(d,done(2))
        self.tick(d)
        self.assertEqual(self.native._submit.call_count,4)
        self.assertEqual(self.tick(d,done(4),done(client)),[done(client)])
        self.assertTrue(d.stats()["canary"])

    def test_prefill_capacity_is_local_to_worker(self):
        replica = engine()
        d = self.create(replicas=(replica,),batch=2,prefill=2)
        d.submit("client")
        self.tick(d)
        d.workers[1].tick()
        self.assertEqual([len(s.running) for s in d._checks.values()],[1,2])
        self.clock = 50_000_000
        self.assertEqual(d.stats()["rollbacks"],1)
        self.assertEqual(self.native.cancel.call_count,1)
        self.assertEqual(replica.cancel.call_count,2)

    def test_arrivals_between_ticks_are_included(self):
        d = self.create(batch=4,prefill=2,probes=[QualityProbe(p,1,b"x") for p in "abcd"])
        self.tick(d,done(1),done(2))
        self.assertEqual(self.native._submit.call_count,2)
        client = d.submit("just arrived")
        self.tick(d)
        suite, = d._checks.values()
        self.assertEqual(set(suite.running),{4})
        self.assertEqual(self.tick(d,done(4),done(client)),[done(client)])
        self.assertEqual(self.tick(d,done(5)),[])
        self.assertTrue(d.stats()["canary"])

    def test_decode_interval_requires_deadline(self):
        for pace,timeout in [(1,None),(-1,50),(True,50),(1.25,50)]:
            with self.assertRaises(ValueError):
                Deployment(self.native,"test",quality_decode_interval=pace,quality_timeout_ms=timeout)

    def test_decode_pacing_and_idle_release(self):
        d = self.create(batch=4,pace=2,probes=[QualityProbe(p,2,b"x") for p in "abcd"])
        client = d.submit("client")
        self.native._submit.side_effect = [BusyError("full"),2,3,4,5]
        first = Event(client,b"y",1,1,1,None)
        self.assertEqual(self.tick(d,first),[first])
        self.tick(d)
        suite, = d._checks.values()
        self.assertEqual(set(suite.running),{2})
        # Existing probes still decode during the admission gap.
        self.assertFalse(self.tick(d,done(2)))
        self.assertFalse(suite.running)
        self.tick(d)
        self.assertEqual(set(suite.running),{3})
        d.cancel(client)
        self.tick(d)
        self.assertEqual(set(suite.running),{3,4,5})
        self.assertFalse(self.tick(d,done(4),done(3),done(5)))
        self.assertTrue(d.stats()["canary"])

    def test_pace_counts_last_start_before_client_began_decoding(self):
        d = self.create(batch=2,pace=3,prefill=2)
        client = d.submit("client")
        first = Event(client,b"y",1,1,1,None)
        self.tick(d,first,done(2))
        self.tick(d)
        self.tick(d)
        self.assertEqual(self.native._submit.call_count,2)
        self.tick(d,done(3))
        self.assertTrue(d.stats()["canary"])

    def test_paced_work_cannot_extend_timeout(self):
        d = self.create(batch=2,pace=100,prefill=1)
        client = d.submit("client")
        self.tick(d,Event(client,b"y",1,1,1,None),done(2))
        self.clock = 50_000_000
        self.assertEqual(self.tick(d,done(client)),[done(client)])
        self.assertEqual(d.audit()[-1][3],"quality-timeout")
        self.assertEqual(self.native._submit.call_count,2)

    def test_decode_pacing_is_local_and_busy_retry_is_free(self):
        replica = engine()
        d = self.create(batch=2,pace=4,prefill=2,replicas=(replica,))
        left,right = d.workers
        client = left.submit("public")
        self.native._submit.side_effect = [BusyError("full"),BusyError("full"),2,3]
        self.tick(d,Event(client,b"y",1,1,1,None))
        self.tick(d)
        self.assertIsNone(left.last_probe_tick)
        self.tick(d)
        self.assertEqual(left.last_probe_tick,2)
        replica.tick.return_value = [done(2),done(1)]
        self.assertFalse(right.tick())
        self.assertEqual(right.last_probe_tick,0)
        self.assertEqual(d.stats()["quality_passed"],1)
        self.tick(d,done(2))
        self.tick(d)
        self.tick(d)
        self.assertEqual(self.native._submit.call_count,4)
        self.tick(d,done(3))
        self.assertTrue(d.stats()["canary"])
