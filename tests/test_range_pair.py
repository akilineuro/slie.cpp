import unittest
from experiments import range_pair as trial,range_pair_eval as ev
from slie_cpp.deployment import _check_sequence_fit


class PairTests(unittest.TestCase):
    def test_split_checks_both_devices(self):
        rows={b:{c:1 for c in trial.HISTORY} for b in trial.t.BACKENDS}
        rows["cpu"][998,1]=100
        rows["metal"][603,8]=8
        rows["metal"][609,8]=None
        train,guards,excluded=trial.pairs(rows)
        self.assertEqual(excluded,[603,609,998])
        self.assertEqual([(i,1) for i,n in train],guards)
        self.assertEqual(len(train),19)

    def test_independent_crossed_controls(self):
        self.assertEqual(len(set(trial.HISTORY+trial.NEW)),188)
        self.assertFalse(set(trial.STARTS)&{i for i,n in trial.HISTORY})
        for i in trial.STARTS:
            self.assertEqual({n for j,n in trial.NEW if j==i},{1,8,20,21,7,9})
        self.assertEqual(set(trial.LENGTHS)-{n for i,n in trial.HISTORY},{7,9})

    def test_pair_requires_one_model(self):
        c={(900,1)}
        d={(900,8)}
        arms=dict(base=c,previous=d,paired=c|d)
        self.assertEqual(ev.compare(arms,list(c|d))["gains"],[])
        self.assertEqual(ev.pair_results(arms,[900])["gained"],[900])
        swapped=dict(base=c,previous=c,paired=d)
        changes=ev.compare(swapped,list(c|d))
        self.assertEqual(changes["lost"],list(c))
        self.assertEqual(changes["gains"],list(d))
        self.assertEqual(ev.pair_results(swapped,[900])["gained"],[])
        with self.assertRaises(ValueError):
            ev.compare(arms,list(c)*2)

    def test_require_all_gates(self):
        s=dict(train=[(288,8)],replay=[(288,1)],required=dict(cpu=[(289,20)]))
        def controls(final):
            return dict(base=set(),previous=set(),paired=final)
        history=controls({(288,1),(288,8),(289,20)})
        fresh=controls({(720,1),(720,8),(720,7)})
        lists=controls({(720,8)})
        def passed(h=history,f=fresh,l=lists):
            return ev.judge(s,"cpu",h,f,l)["passed"]
        self.assertTrue(passed())
        for c in history["paired"]:
            self.assertFalse(passed(h=controls(history["paired"]-{c})))
        for c in fresh["paired"]:
            self.assertFalse(passed(f=controls(fresh["paired"]-{c})))
        self.assertFalse(passed(l=dict(lists,base={(720,1)})))
        self.assertFalse(passed(f=dict(fresh,previous={(731,8)})))

    def test_triple_capture_reports(self):
        report=dict(min_guard_margin="1",initial_nll="1",training_nll=".2",
                    dual_precision="1",positive_margin="1",sequence_rank="4",metal_bf16_capture="1",
                    targets="270",guarded_targets="126",protected_targets="126",
                    max_protected_logit_drift="0")
        _check_sequence_fit(report,90,42,metal_capture=True)
        for key,bad in (("targets","180"),("guarded_targets","84"),("protected_targets","84"),
                        ("metal_bf16_capture","0"),("dual_precision","0")):
            with self.assertRaises(RuntimeError):
                _check_sequence_fit({**report,key:bad},90,42,metal_capture=True)
        with self.assertRaises(RuntimeError):
            _check_sequence_fit(dict(report,targets="180",guarded_targets="84",
                                     protected_targets="84"),90,42)
        del report["metal_bf16_capture"]
        with self.assertRaises(RuntimeError):
            _check_sequence_fit(report,90,42,metal_capture=True)

    def test_shifted_stops_require_both_bounds(self):
        from experiments import range_pair_edges as edges
        self.assertEqual(len(set(edges.CASES)),40)
        self.assertFalse(set(edges.STARTS)&{i for i,n in trial.HISTORY+trial.NEW})
        for x in edges.ORIGINS:
            a,b,c,d=edges.blocks(x)
            self.assertEqual(sum(b),sum(c))
            self.assertNotEqual(b[0],c[0])
            self.assertEqual((a[0],c[0]),(b[0],d[0]))
        x=edges.ORIGINS[0]
        a,b,c,d=edges.blocks(x)
        results=edges.summary(dict(base={a,c},previous={b,c},paired={a,b,c,d}))
        self.assertEqual(results["fixed_stop"],dict(base=[],previous=[x+8],paired=[x+8]))
        self.assertEqual(results["complete"],dict(base=[],previous=[],paired=[x]))
        self.assertEqual(results["fixed_start"]["gained"],[x,x+7])
        self.assertEqual(results["gains"],[d])
