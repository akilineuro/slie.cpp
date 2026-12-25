from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.contrast_targets import select


class ContrastTargets(unittest.TestCase):
    tasks = ((0,3,"x","y"),(2,3,"x","y"))
    pieces = dict(enumerate((b" y",b" +",b" x",b" *",b" 3",b"\n",b" (",b"y",b")",b"\n\n",b" ",b" /",b"  y")))
    whole = (0,3,4,1,2,3,4,5)
    bracket = (6,7,1,2,8,3,4,5)
    term = (0,1,2,3,4,5)
    wrong = (0,3,4,9)

    def pick(self,traces,left=None,right=None):
        return select(self.tasks,traces,(left or [self.bracket,self.whole],right or [self.term]),self.pieces)

    def test_longest_common_prefix(self):
        self.assertEqual(self.pick((self.wrong,self.wrong)),((0,),3,1))

    def test_preserve_correct_choice(self):
        self.assertIsNone(self.pick((self.whole,self.wrong),[self.bracket]))
        self.assertEqual(self.pick((self.whole,self.wrong)),((0,),3,1))

    def test_first_token(self):
        self.assertEqual(self.pick((self.wrong,self.wrong),[self.bracket]),((),6,0))

    def test_skip_equivalent_and_unsupported(self):
        self.assertIsNone(self.pick((self.bracket,self.term)))
        self.assertIsNone(self.pick(((0,11,2,5),self.wrong)))
        self.assertIsNone(self.pick((self.whole[:-1],self.wrong)))

    def test_unreachable(self):
        self.assertIsNone(self.pick(((2,5),self.wrong),[self.whole]))

    def test_formatting(self):
        self.assertIsNone(self.pick((self.wrong,self.wrong),[(12,*self.whole[1:])]))
        self.assertIsNone(self.pick((self.wrong,self.wrong),[(10,*self.whole)]))

    def test_reject_bad_input(self):
        for trace in ((),(False,5),(99,5),(0,5,0,5),(0,)*33):
            with self.assertRaises(ValueError):
                self.pick((trace,self.wrong))
        for labels in ([self.whole]*17,[self.wrong],[self.whole,self.term]):
            with self.assertRaises(ValueError):
                self.pick((self.wrong,self.wrong),labels)
