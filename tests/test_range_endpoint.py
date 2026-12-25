import struct
import unittest

from experiments import range_endpoint as trial,range_endpoint_eval as ev


class EndpointTests(unittest.TestCase):
    def test_new_lengths_and_inputs(self):
        g=trial.growth
        old=sum(g.joint.HISTORY,[])+sum(g.joint.panels().values(),[])
        old+=sum(g.previous.panels().values(),[])+sum(g.panels().values(),[])
        fresh=sum(trial.panels().values(),[])
        self.assertEqual(len(fresh),48)
        self.assertEqual(len({trial.r.prompt(*c) for c in old+fresh}),416)
        self.assertLess(max(len(g.answer(c)) for c in fresh),96)
        self.assertEqual({n for i,n,h in fresh}-{n for i,n,h in old},{16,17})
        self.assertFalse({i for i,n,h in old}&{i for i,n,h in trial.panels()["starts"]})

    def test_selection(self):
        a,b,c,d=(1,2,True),(2,2,True),(3,1,True),(4,2,False)
        groups=dict(repair=[(a,2),(b,5)],preserve=[(c,2),(d,5),(b,2)],
                    hidden=[(d,2)],unstable=[],disagree=[])
        required=dict(cpu=[c],metal=[d])
        self.assertEqual(trial.select(groups,required),([(a,2),(b,5)],[(c,2),(d,5)]))
        for field in ("hidden","preserve","disagree","unstable","repair"):
            changed=dict(groups)
            changed[field]=groups[field]+[(a,2)]
            with self.assertRaises(ValueError):
                trial.select(changed,required)
        with self.assertRaises(ValueError):
            trial.select(dict(groups,repair=[(a,2),(a,5)]),required)

    def test_nested_guards_and_split(self):
        def record(ids):
            return " ".join(map(str,[len(ids)-1,*ids]))+"\n"
        prefix=[42]*64
        a=prefix+[1,11]
        b=a+[2,60]
        c=b+[3,60]
        d=prefix+[4,60]
        data="".join(map(record,[a,b,c,d])).encode()
        # The nested repair and first guard cannot share the same pass.
        self.assertEqual(ev.capture_counts(data,1),(2,2*(65+5+1)))
        self.assertEqual(ev.capture_counts(data,2),(0,2*(65+3+5+1)))
        for bad in (b"1 2 3 4\n",b"0 1\n"):
            with self.assertRaises(ValueError):
                ev.capture_counts(data+bad,1)

    def test_factor_ownership(self):
        def adapter(values,extra=False):
            head=b"SLIEPOS2"+struct.pack("<IIIf",2,61,3,3.)+bytes(96)
            out=[0.]*(61*3)
            out[11*3]=out[60*3+2]=1.
            if extra:
                out[3]=1.
            return head+struct.pack("<6f",*values)+struct.pack("<183f",*out)+bytes(32)
        parent=adapter([0.]*6)
        values=[1.,0.,0.,0.,1.,0.]
        ev.verify_factors(parent,adapter(values))
        for bad in (values[:-2]+[0.,0.],values[:2]+[1.]+values[3:],[float("nan")]+values[1:]):
            with self.assertRaises(ValueError):
                ev.verify_factors(parent,adapter(bad))
        for old,new in ((parent,adapter(values,True)),(adapter([0.]*6,True),adapter(values,True)),
                        (parent,adapter(values)[:-1])):
            with self.assertRaises(ValueError):
                ev.verify_factors(old,new)

    def test_recipe_binds_mode_parent_and_payload(self):
        stats=dict(parent_id="a"*64)
        ids={ev.recipe(b"data",3,stats),ev.recipe(b"new",3,stats),ev.recipe(b"data",4,stats),
             ev.recipe(b"data",3,dict(parent_id="b"*64)),
             ev.recipe(b"data",3,dict(stats,active_qr="1")),
             ev.recipe(b"data",3,dict(stats,active_qr="1",max_qr_passes="33"))}
        self.assertEqual(len(ids),6)

    def test_collected_records_are_bound_to_backend_and_inputs(self):
        from pathlib import Path
        from types import SimpleNamespace
        import tempfile
        import json

        with tempfile.TemporaryDirectory() as root:
            a=SimpleNamespace(dest=Path(root))
            spec={"history":[([],48)]}
            files=["protocol.json","fit.json","endpoint.slie","input.txt"]
            files += [f"cpu-{k}.json" for k in ("history0","base","parent","child")]
            for name in files:
                (a.dest/name).write_bytes(name.encode())
            (a.dest/"cpu-manifest.json").write_text(json.dumps(ev.manifest(a,spec,"cpu")))
            ev.verify_manifest(a,spec,"cpu")
            for name in files:
                (a.dest/name).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    ev.verify_manifest(a,spec,"cpu")
                (a.dest/name).write_bytes(name.encode())

    def test_supplied_prefix_is_not_a_full_repair(self):
        from experiments.range_endpoint_probe import summarize
        data,rows={},{}
        for i,(pred,got,ok) in enumerate([(60,60,True),(60,60,False),(60,11,False),
                                           (60,None,False),(11,11,False)]):
            c=(i,1,True)
            wrong=dict(pred=11,nll=2.,comma=3.,close=1.)
            child=dict(pred=pred,nll=.5,comma=2.,close=3. if pred==60 else 1.)
            data[c,2]=(wrong,wrong,child)
            rows[c]=dict(ok=ok,text=f"[{i}]" if got else "[9]",trace=[(58,),(15+i,),(got,)])
        report=summarize(data,rows)
        self.assertEqual(report["metrics"]["child"]["correct"],4)
        self.assertEqual(report["generation"],dict(complete=1,later_error=1,unreached=1,
                                                    disagreement=1,still_wrong=1))
        self.assertEqual(report["minimum_target_over_alternative"],-1.)

    def test_paired_failures_match_actual_positions(self):
        a,b,c=(1,8,True),(2,8,True),(3,8,True)
        def report(k,gain):
            return dict(regressions=[
                dict(case=a,decision="earlier_close",coverage="outside_replay",position=k),
                dict(case=b,decision="earlier_close",coverage="disputed",position=2)],
                decisions=[dict(case=c,status="complete"),dict(case=b,status="later")],
                lost=[a,b],groups={"both":dict(gains=[gain])})
        result=ev.paired({"cpu":report(2,a),"metal":report(5,b)})
        self.assertEqual(result["common_losses"],[a,b])
        self.assertEqual(result["common_gains"],{"both":[]})
        self.assertEqual(result["common_repairs"],[c])
        self.assertFalse(result["common_early_positions"])
        result=ev.paired({"cpu":report(2,a),"metal":report(2,a)})
        self.assertEqual(result["common_early_positions"],[(a,2)])

    def test_score_crossing(self):
        for x,y,expected in ((0,2,"bracket"),(-2,0,"comma"),(-2,2,"either"),
                             (-.6,.6,"combined_or_tied"),(-1,.5,"combined_or_tied")):
            row=dict(old_lead=1.,old_change=x,new_change=y,new_lead=y-x-1.)
            self.assertEqual(ev.crossing(row),expected)
            with self.assertRaises(ValueError):
                ev.crossing(dict(row,new_lead=10))
