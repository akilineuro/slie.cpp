import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import header_mix as trial


class CoverageTests(unittest.TestCase):
    def test_fixed_budget(self):
        self.assertEqual(trial.branches(-1),[])
        for level in range(5):
            roots=trial.branches(level)
            self.assertEqual(len(set(roots)),4)
            self.assertEqual(sum(any(p.startswith(k) for k in roots) for p in trial.PROMPTS),6*level)
        with self.assertRaises(ValueError):
            trial.branches(5)

    def test_boundaries(self):
        roots=[[1,2],[1,2,3],[1,2,3,4]]
        self.assertEqual(trial.matched([1,2,3,4],roots),3)
        self.assertEqual(trial.matched([1,2,3,4,5],roots),4)
        self.assertEqual(trial.matched([1,2,9,4],roots),2)
        self.assertEqual(trial.matched([2,3,4],roots),0)

    def test_corrupted_run(self):
        n=trial.cap(0)
        events=[[1,"01",None,98,110] for _ in range(n)]
        events[-1][2]="length"
        row=dict(submit=0,times=list(range(1,n+1)),events=events)
        ticks=[dict(admitted=1,active=int(i<n),queued=0,at=i,capacity=2048,hits=98,
                    reserved=320,resident=320,pending_prefill=0) for i in range(1,n+1)]
        record=dict(level=4,rows=[row],ticks=ticks,warm=.05,duration=n)
        plan=dict(cache={"4":[98]},lengths=[110])
        refs=[dict(events=[[1,"01",None,0,110]]*16)]
        with patch.object(trial,"COUNT",1):
            def score():
                return trial.score(plan,refs,4,record)
            self.assertEqual(score()["rate"],1)
            for obj,key,value in [(events[0],0,2),(events[0],1,"02"),(events[0],2,"stop"),
                                  (events[1],3,64),(events[2],4,111),(ticks[-1],"hits",64),
                                  (ticks[-1],"reserved",384),(ticks[-1],"pending_prefill",1),
                                  (row["times"],2,1),(record,"level",3)]:
                saved=obj[key]
                obj[key]=value
                with self.assertRaises(ValueError):
                    score()
                obj[key]=saved
