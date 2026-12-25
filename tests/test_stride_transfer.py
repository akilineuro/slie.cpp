from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import audit_stride as audit
    import stride_transfer as trial
finally:
    sys.path.remove(str(ROOT/"experiments"))


class Stride(unittest.TestCase):
    def test_gate(self):
        start = dict(first=set(),renamed=set(),new=set(),controls={1})
        end = dict(start,renamed={2},new={7})
        self.assertTrue(audit.gate(audit.compare(start,end)))
        for name in ("renamed","new","controls"):
            self.assertFalse(audit.gate(audit.compare(start,{**end,name:set()})))

    def test_operation_grading(self):
        task = ("prefix5","a","k","")
        self.assertTrue(audit.grade(task,b" a[:k:5]\n"))
        self.assertFalse(audit.grade(task,b" a[:k:4]\n"))
        self.assertFalse(audit.grade(task,b" a[:k:5]"))
        self.assertFalse(audit.grade(task,b" unknown()\n"))

    def test_reserved(self):
        self.assertEqual(len({name for name,*_ in trial.NEW}),10)
        self.assertFalse({name for name,*_ in trial.NEW}&{name for name,*_ in trial.h.OPERATIONS})
        for _,_,a,b in trial.NEW:
            for n in (0,1,7,32,64):
                for k in range(n+1):
                    self.assertEqual(tuple(a(list(range(n)),k)),tuple(b(n,k)))
