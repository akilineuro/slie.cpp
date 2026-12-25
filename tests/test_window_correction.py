import time
import unittest
from unittest.mock import patch

from slie_cpp.window_correction import Conflict, locate, select


class ConflictSelection(unittest.TestCase):
    def test_budget_and_duplicates(self):
        def conflict(prefix,kind,loss,target=3):
            return Conflict("plain",0,1,kind,(prefix,),target,4,loss,.12)
        a = conflict(1,"interior",.3)
        b = conflict(1,"interior",.4)
        c = conflict(2,"termination",3.)
        d = conflict(3,"opening",1.)
        self.assertEqual(select([c,d,a,b],2),[b,d])
        self.assertEqual(select([b,a,c,d],1),[b])
        for n in (0,True,33):
            with self.assertRaises(ValueError):
                select([a],n)
        for bad in (conflict(1,"interior",1,5),conflict(3,"opening",float("nan"))):
            with self.assertRaises(ValueError):
                select([a,bad],2)

    def test_first_native_conflict_preserves_sequence_boundary(self):
        data = dict(expires=time.time()+100,plan="a"*64,groups={
            "plain":[dict(x=[1],y=[2,3,4],selected=0)],
            "header":[dict(x=[9],y=[2],selected=0)]})
        good = [(2,2,.1),(3,3,.1),(4,4,.2)]
        changed = [(2,2,.1),(3,7,.5),(4,5,.6)]
        rival = [(2,2,.1),(7,7,.2),(4,4,.2)]
        parent = [(2,2,.1),(7,3,.3),(4,4,.2)]
        batch = [[changed],[good,parent],[changed,rival],[[good[0]]]]
        with (patch("slie_cpp.window_correction.pieces",return_value={3:(False,b"3")}),
              patch("slie_cpp.window_correction.scores",side_effect=batch*2) as scorer):
            found,report = locate("model","build",data,"payload",lambda:True)
        self.assertEqual(scorer.call_args_list[2].args[1], [([1],[2,3,4]),([1],[2,7,4])])
        self.assertEqual(report["serial"]["plain"]["interior"],1)
        item, = select(found,4)
        self.assertEqual((item.prefix,item.target,item.rival,item.kind),((1,2),3,7,"interior"))
        self.assertAlmostEqual(item.lift,.5)
        with self.assertRaises(PermissionError):
            locate("model","build",data,"payload",lambda:False)

    def test_retained_requires_both_schedules_and_ranks_whole_windows(self):
        from slie_cpp.window_correction import retained
        data = dict(expires=time.time()+100,plan="a"*64,groups={
            "plain":[dict(x=[1],y=[2,3],selected=None)],
            "header":[dict(x=[9],y=[2],selected=0)]})
        traces = {"serial":{"plain":[[(2,2,.1),(3,3,.8)]],"header":[[(2,2,.6)]]},
                  "batch":{"plain":[[(2,2,.7),(3,3,.2)]],"header":[[(2,2,.2)]]}}
        self.assertEqual(retained(data,traces,2),[("plain",0,1),("header",0,0)])
        traces["batch"]["plain"][0][0] = (2,4,.9)
        self.assertEqual(retained(data,traces,2),[("header",0,0)])
        with self.assertRaises(ValueError):
            retained(data,traces,0)
