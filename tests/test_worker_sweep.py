import math
import unittest
from experiments.worker_sweep import schedule


class SweepTests(unittest.TestCase):
    def test_reversal(self):
        runs=schedule([(3,0),(5,64)],[1,4],3)
        settings=[(r["rate"],r["active"],r["decode_prefill_budget"]) for r in runs]
        grid=[(1,3,0),(1,5,64),(4,3,0),(4,5,64)]
        self.assertEqual(settings,grid+grid[::-1]+grid)
        self.assertEqual([r["repeat"] for r in runs],[1]*4+[2]*4+[3]*4)

    def test_cpu_width(self):
        self.assertEqual(schedule([(129,0)],[1],1,"cpu")[0]["active"],129)
        self.assertEqual(schedule([(129,0)],[1],1,"metal")[0]["active"],129)
        for backend,width in (("metal",2**31),("cpu",2**31),("unknown",1)):
            with self.assertRaises(ValueError):
                schedule([(width,0)],[1],1,backend)

    def test_invalid_grid(self):
        worker=[(4,0)]
        for workers,rates,n in ((worker,[1],0),(worker,[],1),([],[1],1),(worker*2,[1],1),
                                (worker,[1,1],1),(worker,[math.nan],1),(worker,[math.inf],1),
                                ([(2**31,0)],[1],1),([(1,-1)],[1],1)):
            with self.assertRaises(ValueError):
                schedule(workers,rates,n)
