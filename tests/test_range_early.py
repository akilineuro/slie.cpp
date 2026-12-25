from pathlib import Path
from types import SimpleNamespace
import unittest

from experiments import range_early as early


class EarlyReplayTests(unittest.TestCase):
    def test_unseen_panels(self):
        trial=early.trial
        g=trial.growth
        old=sum(g.joint.HISTORY,[])
        for stage in (g.joint,g.previous,g,trial):
            old+=sum(stage.panels().values(),[])
        fresh=sum(early.panels().values(),[])
        self.assertEqual(len(fresh),48)
        self.assertEqual(len({trial.r.prompt(*c) for c in old+fresh}),464)
        self.assertLess(max(len(g.answer(c)) for c in fresh),112)
        self.assertEqual({n for i,n,h in fresh}-{n for i,n,h in old},{18,19})
        self.assertFalse({i for i,n,h in old}&{i for i,n,h in early.panels()["starts"]})

    def test_only_known_commas_on_lost_sequences(self):
        a,b,c=(0,4,True),(2,4,True),(4,4,True)
        spec=dict(guards=[(a,8),(a,11)],train=[(c,5)])
        def loss(case,k):
            return dict(case=case,position=k,decision="earlier_close")
        reports=dict(cpu=dict(regressions=[loss(a,5)]),metal=dict(regressions=[loss(a,5),loss(b,5)]))
        known=[(a,2),(a,5),(a,8),(b,2),(b,8),(b,11),(c,2)]
        self.assertEqual(early.expand(spec,reports,known),[(a,2),(a,5),(a,8),(a,11),(b,2),(b,8)])
        with self.assertRaises(ValueError):
            early.expand(spec,reports,[(a,8)])
        with self.assertRaises(ValueError):
            early.expand(dict(spec,train=[(a,2)]),reports,known)
        with self.assertRaises(ValueError):
            early.expand(spec,dict(cpu=dict(regressions=[loss(a,11)])),known)

    def test_history_maps_to_same_parent(self):
        a=SimpleNamespace(growth=Path("seven"),eighth=Path("eight"))
        spec=dict(history=[1,2,3],sibling="id")
        def paths(s):
            return [str(early.ev.parent_record(a,s,"cpu",i)) for i in range(len(s["history"]))]
        expected=["seven/cpu-history0.json","seven/cpu-child.json"]
        self.assertEqual(paths(spec),expected+["eight/cpu-parent.json"])
        self.assertEqual(paths(dict(history=[1,2])),expected)

    def test_recovered_and_displaced_losses(self):
        from experiments.range_early_eval import compare
        from experiments.range_decisions import WATCH,TEXT
        def row(text,ok):
            trace=[]
            for char in text:
                token=next(t for t,x in TEXT.items() if x==char)
                trace.append((token,[float(w==token) for w in WATCH]))
            return dict(text=text,ok=ok,trace=trace)
        a,b,c=(0,3,True),(1,3,True),(2,3,True)
        old={a:row("[0]",False),b:row("[1]",False),c:row("[2, 3, 4]",True)}
        new={a:row("[0, 1, 2]",True),b:row("[1, 2]",False),c:row("[2]",False)}
        args=({a,b},{a,b,c},{(a,2)},{(b,2)})
        report=compare(old,new,*args)
        self.assertEqual(report["counts"],{"gain/later_close":1,"loss/earlier_close":1})
        self.assertEqual(report["recovery"],{"protected/complete":1,"disputed/later":1})
        d=(180,1,True)
        cut=compare({d:row("[180]",True)},{d:row("[1]",False)},set(),{d},set(),set())
        self.assertEqual(cut["counts"],{"loss/closed_inside_number":1})
        with self.assertRaises(ValueError):
            compare(old,new,*args[:-1],set())
        with self.assertRaises(ValueError):
            compare(old,{a:new[a]},*args)

    def test_score_drift_requires_identical_prefix(self):
        from experiments.range_early_eval import drift
        c=(0,3,True)
        def sample(text,token,x):
            return {c:dict(text=text,trace=[(58,[]),(15,[]),(token,[0.,x,2.])])}
        before=sample("[0,",11,3.)
        after=sample("[0]",60,1.)
        self.assertEqual(drift(before,after,{(c,2),(c,5)}),
                         dict(total=2,matched=1,changed=1,over_tolerance=1,max_drift=2.))
        self.assertIsNone(drift(before,sample("[1,",11,4.),{(c,2)})["max_drift"])

    def test_shift_in_parent_error(self):
        from experiments.range_early_eval import loss_positions
        c=(180,1,True)
        parent={c:dict(ok=False,text="[180, 181]")}
        child={c:dict(ok=False,text="[1]")}
        self.assertEqual(loss_positions(parent,child,[c]),dict(earlier=1))
        self.assertEqual(loss_positions(child,parent,[c]),dict(later=1))
        self.assertEqual(loss_positions(parent,parent,[c]),dict(same=1))
        with self.assertRaises(ValueError):
            loss_positions(parent,{c:dict(ok=True)},[c])

    def test_digit_controls_require_two_correct_winners(self):
        from experiments.range_early_eval import digit_risk
        from experiments.range_decisions import WATCH
        c=(180,1,True)
        def rows(token):
            scores=[float(t==token) for t in WATCH]
            return {c:dict(text="[1]" if token==60 else "[18",
                           trace=[(58,[]),(16,[]),(token,scores)])}
        a,b=rows(23),rows(60)
        report=digit_risk(a,a,b)
        self.assertEqual(report["compared"],1)
        self.assertEqual(report["cuts"],[dict(case=c,position=2,digit=8,parent=1.,sibling=1.,child=-1.)])
        self.assertEqual(digit_risk(a,b,b),dict(compared=0,cuts=[]))
        b[c]["trace"][2]=a[c]["trace"][2][0],b[c]["trace"][2][1]
        with self.assertRaises(ValueError):
            digit_risk(a,b,rows(60))
