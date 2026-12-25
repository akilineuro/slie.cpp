import struct
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
from experiments import range_growth as trial,range_growth_eval as ev


class GrowthTests(unittest.TestCase):
    def test_fresh_panel(self):
        tasks = sum(trial.joint.HISTORY,[])+sum(trial.joint.panels().values(),[])
        tasks += sum(trial.previous.panels().values(),[])
        fresh = sum(trial.panels().values(),[])
        self.assertEqual(len({trial.r.prompt(*c) for c in tasks+fresh}),368)
        self.assertEqual(len(fresh),48)
        self.assertLess(max(len(trial.answer(c)) for c in fresh),80)
        self.assertFalse({n for i,n,h in fresh if n!=8}&{n for i,n,h in tasks})

    def test_no_replay_of_failed_or_disputed_decision(self):
        c = (22,3,True)
        groups = dict(correct=[(c,3)],disagree=[(c,7)],preserve=[])
        train,guards = trial.select(groups,{(c,11)},[c,(23,3,True)])
        self.assertEqual(train,[(c,3),(c,11)])
        self.assertEqual(guards,[((23,3,True),7),((23,3,True),11)])
        for errors in (set(),{(c,7),(c,11)}):
            with self.assertRaises(ValueError):
                trial.select(groups,errors,[c])
        with self.assertRaises(ValueError):
            trial.select(dict(groups,preserve=[(c,11)]),{(c,11)},[c])

    def test_record_target_and_prefix(self):
        c = (2,2,True)
        s = dict(train=[(c,2)],guards=[(c,5)])
        a = SimpleNamespace(build=Path("build"),model="test")
        raw = b"1 2\n58 17 11 220 18 60\n"*2
        with patch.object(trial.subprocess,"check_output",return_value=raw):
            self.assertEqual(trial.encode(a,s),b"4 1 2 58 17 11\n7 1 2 58 17 11 220 18 60\n")
            for k in (0,2,6):
                with self.assertRaises(ValueError):
                    trial.encode(a,dict(s,guards=[(c,k)]))
        with patch.object(trial.subprocess,"check_output",return_value=raw.replace(b"17",b"18")):
            with self.assertRaises(ValueError):
                trial.encode(a,s)

    def test_only_new_comma_and_existing_bracket(self):
        def make(rank):
            header = b"SLIEPOS2"+struct.pack("<IIIf",2,64,rank,rank)+bytes(96)
            inputs = [2,3,4,5] if rank==2 else [9,3,4,5,6,7]
            outputs = [0.]*(rank*64)
            outputs[60*rank] = outputs[15*rank+1] = 1.
            if rank==3:
                outputs[11*rank+2] = 1.
            return header+struct.pack("<%df"%(rank*66),*inputs,*outputs)+bytes(32)
        parent,child = make(2),make(3)
        ev.verify_factors(parent,child)
        for index,value in ((0,2),(2,0),(4,float("nan")),(6+11*3+2,0),(6+60*3,0),(6+3*10+2,1)):
            bad = bytearray(child)
            struct.pack_into("<f",bad,120+4*index,value)
            with self.assertRaises(ValueError):
                ev.verify_factors(parent,bad)

    def test_whole_answer_and_transfer_gates(self):
        c = (5,3,True)
        fresh = {"starts":[(160,8,True)],"lengths":[(0,1,True)],"both":[(177,15,True)]}
        spec = dict(history=[([c],48)],fresh=fresh,max_fresh=80,previous_repairs=[],
                    train=[(c,5)],required=dict(cpu=[]),disagreements=[])
        def row(case,ok):
            i,n,h = case
            return dict(start=i,length=n,hit=h,ok=ok,finish="stop",text=trial.answer((i,n+int(not ok),h)))
        cases = sum(fresh.values(),[])
        records = {"cpu-history0.json":[row(c,True)],"cpu-child.json":[row(t,True) for t in cases],
                   "cpu-parent.json":[row(t,False) for t in cases],"cpu-base.json":[row(t,False) for t in cases]}
        def score():
            with patch.object(ev,"read",side_effect=lambda p:records[p.name]), \
                    patch.object(ev.decisions,"validate"),patch.object(ev.decisions,"transitions",return_value={}):
                return ev.score(SimpleNamespace(dest=Path("test")),spec,"cpu")
        self.assertTrue(score()["passed"])
        records["cpu-history0.json"]=[row(c,False)]
        self.assertFalse(score()["passed"])
        self.assertEqual(score()["decisions"][0]["status"],"later")
        records["cpu-history0.json"]=[row(c,True)]
        records["cpu-parent.json"][2]=row(cases[2],True)
        self.assertFalse(score()["passed"])
