from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.repair_scope import RepairScope


class ExactRepairTests(unittest.TestCase):
    def setUp(self):
        self.context = dict(checkpoint="a"*64,parent="b"*64,repair="c"*64,kv_format="int4")
        self.prompt = "def f(books, folders):\n    return"
        self.scope = RepairScope.verified(**self.context,prompts=(self.prompt,))

    def test_only_exact(self):
        self.assertTrue(self.scope.matches(self.prompt,**self.context))
        self.assertNotIn("books",repr(self.scope))
        for value in (None, "", self.prompt+" ",self.prompt+"\0",self.prompt.replace("books","pens"),"\ud800"):
            self.assertFalse(self.scope.matches(value,**self.context))
        for field in self.context:
            bad=dict(self.context)
            bad[field]="fp32" if field=="kv_format" else "d"*64
            self.assertFalse(self.scope.matches(self.prompt,**bad))

    def test_reject_invalid_scopes(self):
        for p in ((),("a","a"),("a"*65537,),tuple(str(i) for i in range(257)),["a"],("a\0",)):
            with self.assertRaises(ValueError):
                RepairScope.verified(**self.context,prompts=p)
        for invalid in (dict(parent=self.context["repair"]),dict(repair="a"),dict(kv_format="fp8")):
            with self.assertRaises(ValueError):
                RepairScope.verified(**(self.context|invalid),prompts=("a",))
