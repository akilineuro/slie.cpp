import unittest
from experiments.step_shapes import buckets,stats
from experiments.decode_page import summarize


class StepShapeTests(unittest.TestCase):
    def test_shared_step_counted_once(self):
        t=dict(begin=.05,native_return=.1,prefill=128,chunks=[[0,64],[1,64]],
               decode=1,commands=2,events=[[2,3,True]])
        d=dict(rows=[dict(id=i,prompt_tokens=300,status=200) for i in range(3)],ticks=[[t]])
        result=stats(next(iter(buckets(d,{0,1}).values())))
        self.assertEqual(result["steps"],1)
        self.assertEqual(result["late_long_participations"],2)
        self.assertEqual(result["late_long_step_ms"],50)
        self.assertEqual(result["commands"],2)
        del t["commands"]
        self.assertIsNone(stats(next(iter(buckets(d,{0,1}).values())))["commands"])
        t["prefill"]=64
        with self.assertRaises(ValueError):
            buckets(d,{0})

    def test_matched_commands(self):
        rows=[dict(width=w,joined=b,digest="x",commands=1 if b else 2,
                   gpu_sum_ms=2,host_ms=1 if b else 3)
              for w in (1,2,3) for b in (False,True,True,False)]
        self.assertEqual(summarize(rows)[3]["pairs_won"],2)
        for key,value in (("commands",1),("digest","y"),("joined",True)):
            with self.assertRaises(ValueError):
                summarize([{**rows[0],key:value},*rows[1:]])
