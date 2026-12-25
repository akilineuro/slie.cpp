import unittest
from fractions import Fraction

from experiments.scale_demand import demand


class DemandTests(unittest.TestCase):
    def test_billion(self):
        self.assertEqual(demand(10**9,Fraction(1,100),20,1024,200,0),
                         (10**7,10**6,1024*10**6,200*10**6))
        self.assertEqual(demand(10**9,1,20,1024,200,512),
                         (10**9,10**8,512*10**8,20*10**9))

    def test_reuse_and_partial_streams(self):
        self.assertEqual(demand(1,Fraction(1,3),3,64,2,64),
                         (Fraction(1,3),Fraction(1,2),0,1))

    def test_invalid_inputs(self):
        for i,v in enumerate((0,2,-1,-1,0,65)):
            args=[100,1,20,64,10,0]
            args[i]=v
            with self.assertRaises(ValueError):
                demand(*args)
