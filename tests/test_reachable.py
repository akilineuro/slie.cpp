import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.reachable import decision


class Reachable(unittest.TestCase):
    task = (2,7,"debit","credit")
    pieces = dict(enumerate((b" credit",b" +",b" ",b"7",b" *",b" debit",b"\n",
                             b"\n\n",b"  credit",b" /",b" -",b"",b"  ")))
    wrong = [0,1,2,3,7]
    canonical = [2,3,4,5,1,0,6]
    alternate = [0,1,2,3,4,5,6]

    def pick(self,generated,*options):
        return decision(self.task,generated,options,self.pieces)

    def test_extend_instead_of_restarting(self):
        for choices in ((self.canonical,self.alternate),(self.alternate,self.canonical)):
            self.assertEqual(self.pick(self.wrong,*choices),(4,4))

    def test_correct_alternatives_never_supervised(self):
        self.assertIsNone(self.pick(self.alternate,self.canonical))
        self.assertIsNone(self.pick(self.canonical,self.alternate))

    def test_unsupported_or_truncated(self):
        self.assertIsNone(self.pick([0,9,2,3,6],self.alternate))
        self.assertIsNone(self.pick(self.wrong[:-1],self.alternate))

    def test_no_formatting_target(self):
        self.assertIsNone(self.pick(self.wrong,self.canonical))
        self.assertIsNone(self.pick(self.wrong,[8,*self.alternate[1:]]))
        self.assertIsNone(self.pick(self.wrong,[0,1,12,*self.alternate[3:]]))

    def test_operator_change(self):
        wrong = [0,10,*self.alternate[2:]]
        self.assertEqual(self.pick(wrong,self.alternate),(1,1))

    def test_unverified_label(self):
        for label in ([0,6],self.alternate[:-1],[0,9,2,3,6]):
            with self.assertRaises(ValueError):
                self.pick(self.wrong,self.alternate,label)

    def test_invalid_trace(self):
        for row in ([],[True,6],[-1,6],[0,11,6],[0,6,0,6],[0]*33):
            with self.assertRaises(ValueError):
                self.pick(row,self.alternate)
