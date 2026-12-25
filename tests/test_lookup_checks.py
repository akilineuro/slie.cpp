from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.lookup_checks import checked_lookup


class LookupChecks(unittest.TestCase):
    def test_shapes_and_first_line(self):
        for pair in ((1,2),[1,2]):
            groups=([pair],[pair])
            self.assertEqual(checked_lookup("items",*groups,b" items\nignored",trusted=True),b" items\n")
            expected=b" set(items)\n" if type(pair) is tuple else None
            self.assertEqual(checked_lookup("items",*groups,b" set(items)\nignored",trusted=True),expected)

    def test_untrusted_or_unsupported(self):
        good=[(0,1)]
        for trust in (False,None,1,"yes"):
            self.assertIsNone(checked_lookup("data",good,good,b" data\n",trusted=trust))
        for name in ("set","else","__debug__","x.y","x\n","",1,"x"*129):
            self.assertIsNone(checked_lookup(name,good,good,b" data\n",trusted=True))
        for bad in (None,[],[(True,1)],[(0,1,2)],[(1<<64,0)],[[0,1]],good*4097,[object()]):
            self.assertIsNone(checked_lookup("data",good,bad,b" set(data)\n",trusted=True))
            self.assertIsNone(checked_lookup("data",bad,good,b" set(data)\n",trusted=True))
        for line in (" data\n",b" data",b"data\n",b" data()\n",b" data; other\n",b" data\n"+b"x"*4096,
                     b" set(other)\n",b" data # extra\n",b" data\x00\n"):
            self.assertIsNone(checked_lookup("data",good,good,line,trusted=True))
