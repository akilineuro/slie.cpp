from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.binding_checks import checked_binding


class BindingChecks(unittest.TestCase):
    block = b"ENTRY_WIDTH = 374\nCOLUMN_DEPTH = 926\n"
    key = b"ENTRY_WIDTH"

    def test_regression_and_truncation(self):
        for line in (b" 926\n",b" 374",b"374\n",b" 374; pass\n",b" 374\r\n",
                     b" 0374\n",b" 374 # x\n",b" 374\n"+b"x"*4092,None," 374\n"):
            self.assertIsNone(checked_binding(self.block,self.key,line,trusted=True))
        for line in (b" 374\n",b"\t374 \n"):
            self.assertEqual(checked_binding(self.block,self.key,line+b"junk",trusted=True),line)

    def test_scope(self):
        line = b" 374\n"
        self.assertIsNone(checked_binding(self.block,self.key,line))
        self.assertIsNone(checked_binding(self.block,self.key,line,trusted=1))
        for key in (b"ENTRY",b"UNKNOWN","ENTRY_WIDTH",None):
            self.assertIsNone(checked_binding(self.block,key,line,trusted=True))
        for block in (self.block*2,self.block[:-1],self.block+b"pass\n",self.block+b"X = 01\n",
                      self.block+b"X = -1\n",self.block+b"X = "+b"9"*19+b"\n",
                      self.block+b"\n",self.block+b"a"*4096,None):
            self.assertIsNone(checked_binding(block,self.key,line,trusted=True))
        self.assertEqual(checked_binding(b"A = 0\nAA = 1\n",b"A",b" 0\n",trusted=True),b" 0\n")
