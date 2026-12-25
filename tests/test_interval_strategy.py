from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import interval_fit as f
from experiments import interval_strategy as s
from slie_cpp.interval_checks import verdict


class IntervalTrial(unittest.TestCase):
    def test_all_specs(self):
        tasks=s.TASKS+f.FRESH
        self.assertEqual(len(set(map(s.q.prompt,tasks))),64)
        for t in tasks:
            (l,r,price),_,x,y,_=t
            grid,_=s.sites(t)
            first=x if l else x+" + 1"
            last=y+" + 1" if r else y
            expr=f"{price} for i in range({first}, {last})"
            for text in (expr,"["+expr+"]"):
                self.assertEqual(verdict(x,y,grid,f" sum({text})\n".encode()),"pass")
            wrong=f" sum({price+1} for i in range({first}, {last}))\n"
            self.assertEqual(verdict(x,y,grid,wrong.encode()),"fail")

    def test_reject_unverified(self):
        grid=[(x,y,y-x) for x in range(-5,0) for y in range(5)]
        for text in ("sum(1 for i in range(x, y) if i)", "sum(1 for i in range(x, y, 2))",
                     "sum([1 for i in range(x, y))","sum(1 for i in range(x, y)])",
                     "sum(1 for i in range(x, y)) or error()", "sum(i for i in range(x, y))",
                     "sum(01 for i in range(x, y))","sum(1 for i in range(x, y + 2))"):
            self.assertEqual(verdict("x","y",grid,(" "+text+"\n").encode()),"unknown")
        raw=b" sum(1 for i in range(x, y))\n"
        self.assertEqual(verdict("x","y",grid,raw[:-1]),"unknown")
        self.assertEqual(verdict("x","y",grid[:-1],raw),"unknown")
        self.assertEqual(verdict("x","y",[(y,x,x-y) for x,y,_ in grid],raw),"unknown")
        for name in ("sum","range"):
            self.assertEqual(verdict(name,"y",grid,raw.replace(b"x",name.encode())),"unknown")

    def test_group_loss(self):
        gain=[0,4,4,0,["group"],[]]
        row=dict(fit=gain,original=gain,count=gain,cost=gain)
        self.assertTrue(f.gate([row,row]))
        self.assertFalse(f.gate([row]))
        self.assertFalse(f.gate([row,dict(row,count=[0,3,3,0,[],[]])]))
        self.assertFalse(f.gate([row,dict(row,original=[2,5,4,1,[],[]])]))

    def test_prefix_order(self):
        self.assertNotEqual(s.prefix("examples"),s.prefix("reversed"))
        self.assertEqual(s.prefix("examples").strip().split("\n\n"),
                         s.prefix("reversed").strip().split("\n\n")[::-1])

    def test_gated_retry(self):
        from experiments.interval_retry import select
        task=s.TASKS[0]
        good=dict(raw=b" last - first + 1\nextra()".hex())
        bad=dict(raw=b" last - first\n".hex())
        unknown=dict(raw=b" custom(first,last)\n".hex())
        self.assertIs(select(task,good,bad),good)
        self.assertIs(select(task,unknown,good),unknown)
        self.assertIs(select(task,bad,unknown),bad)
        self.assertEqual(bytes.fromhex(select(task,bad,good)["raw"]),b" last - first + 1\n")
