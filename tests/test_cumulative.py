from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from slie_cpp.retention import cumulative
    from cumulative_fit import fresh,window,select
    from cumulative_witnesses import evidence
    from audit_cumulative import evaluate,OLD,TOTAL
finally:
    del sys.path[:3]


class Cumulative(TestCase):
    a = {0:"pass",1:"wrong",2:"pass",3:"pass"}
    b = {0:"wrong",1:"pass",2:"unsupported",3:"pass"}
    c = {0:"pass",1:"pass",2:"unsupported",3:"pass"}

    def test_all_earlier_passes(self):
        result = cumulative(self.a,self.b,self.c,parent_extra=(2,),candidate_extra=(2,))
        self.assertTrue(result.passed)
        self.assertEqual((result.retained_gains,result.earlier_gains),(1,1))
        lost = cumulative(self.a,self.b,self.b,parent_extra=(2,))
        self.assertEqual(lost.missing_repairs,(0,))
        self.assertEqual(lost.supplemental_losses,(2,))
        self.assertFalse(lost.passed)
        self.assertTrue(cumulative(self.a,self.b,{**self.c,2:"pass"},parent_extra=(2,)).passed)

    def test_supplement_cannot_mask_primary_losses(self):
        changed = {**self.c,0:"unsupported",1:"unsupported"}
        result = cumulative(self.a,self.b,changed,parent_extra=(2,),candidate_extra=(0,1,2))
        self.assertEqual(result.primary_losses,(1,))
        self.assertEqual(result.missing_repairs,(0,))
        self.assertEqual(result.retained_gains,0)
        self.assertFalse(result.passed)

    def test_malformed(self):
        for ids in ((2,2),(False,),[2],(4,),(1,),(0,)):
            with self.assertRaises(ValueError):
                cumulative(self.a,self.b,self.c,parent_extra=ids)
        for bank in ({},{0:"pass"},{**self.b,3:"other"},{False:"pass",1:"pass",2:"pass",3:"pass"}):
            with self.assertRaises(ValueError):
                cumulative(self.a,self.b,bank)
        with self.assertRaises(ValueError):
            cumulative(self.a,dict.fromkeys(self.b,"wrong"),self.c)

    def test_windows(self):
        self.assertEqual(window("int4",[8,9],[1,2,3,4,5],2,True),(["span",3,8,9,1,2,3,4],3))
        self.assertEqual(window("fp32",[8,9],[1,2,3,4,5],2,False),(["keep-fp32",3,8,9,1,2],2))
        self.assertEqual(window("int8",[8,9],[1,2],2,False),(["keep-int8",3,8,9,1],1))
        with self.assertRaises(ValueError):
            window("int8",[8],[1],2,True)

    def test_verified_alternative(self):
        self.assertEqual(select(list(self.a.values()),list(self.b.values()),[2]),([1],[0]))
        for ids in ([1],[2,2],[5]):
            with self.assertRaises(ValueError):
                select(list(self.a.values()),list(self.b.values()),ids)

    def test_separate_gates(self):
        self.assertEqual(len({t[-1] for t in fresh()}),128)
        ancestor = ["wrong"]*OLD
        ancestor[0] = "pass"
        full = ["wrong"]*TOTAL
        full[1] = "pass"
        child = full.copy()
        child[0] = "pass"
        child[OLD:OLD+2] = ["pass"]*2
        groups = dict(gains=[1],repairs=[0],supplement=[])
        extra = dict(full=[],child=[])
        def check():
            return evaluate(ancestor,dict(full=full,child=child),extra,groups)["passed"]
        self.assertFalse(check())
        child[-2:] = ["pass"]*2
        self.assertTrue(check())
        full[OLD+3] = "pass"
        self.assertFalse(check())
        full[OLD+3] = "unsupported"
        extra["full"] = [OLD+3]
        self.assertFalse(check())
        child[OLD+3] = "pass"
        self.assertTrue(check())
        child[1] = "wrong"
        self.assertFalse(check())
        groups["repairs"] = []
        with self.assertRaises(ValueError):
            check()

    def test_witnesses(self):
        task = ["head",9,"items","m",""]
        self.assertEqual(evidence(task,b" items[:m * 9]\n"),["reviewed",2,1,(0,),(0,1)])
        self.assertEqual(evidence(task,b" items[:m::9]\n"),["syntax"])
        self.assertEqual(evidence(task,b" items[:m"),["incomplete"])
        self.assertEqual(evidence(task,b" items[:m]\n")[0],"slice")
        self.assertEqual(evidence(task,b" [items[i] for i in range(m)]\n")[0],"range")
        for line in (b" items[:m:9]\n",b" [items[i] for i in range(0,m,9)]\n",b" mystery(items)\n"):
            with self.assertRaises(ValueError):
                evidence(task,line)
