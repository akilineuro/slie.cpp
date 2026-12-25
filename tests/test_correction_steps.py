from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.correction_steps import shared_steps


class SharedSteps(unittest.TestCase):
    def test_later_prefix(self):
        self.assertEqual(shared_steps((1,5,3),(1,2,3),((1,2,4),(1,2,6))),(1,2))
        self.assertEqual(shared_steps((4,),(1,2,3),((1,3),(1,4,5))),(0,1))

    def test_disagreement(self):
        for runs in (((1,3),(1,2,4)),((1,2,3),(1,2,4)),((1,2),(1,2,4)),((4,2,3),(4,2,3))):
            self.assertEqual(shared_steps((5,),(1,2,3),runs),(0,))

    def test_invalid(self):
        for row in ((),(1,)*33,(True,),(-1,),(2**32,),[3],(1,2),(1,2,3,4)):
            with self.assertRaises(ValueError):
                shared_steps(row,(1,2,3),((1,2,4),(1,2,5)))
        for rows in ((),((1,),),((1,),)*9,((1,),(False,))):
            with self.assertRaises(ValueError):
                shared_steps((5,),(1,2),rows)
