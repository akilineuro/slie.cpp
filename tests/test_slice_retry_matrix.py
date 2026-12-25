from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_retry_matrix import gate,compare,check_rules,LISTS,ALL,GROUPS,q
from experiments.slice_confirm_plan import TEST,rule,verify
from experiments.slice_live_plan import choices


class MatrixTests(unittest.TestCase):
    def test_panels_and_oracles(self):
        check_rules()
        self.assertEqual(len(LISTS),56)
        self.assertEqual(len(TEST),24)
        self.assertEqual(len(set(map(q.prompt,ALL+TEST))),len(ALL)+len(TEST))
        for i in range(len(TEST)):
            for n in range(65):
                for k in range(n+1):
                    self.assertEqual(rule(i,n,k,False),rule(i,n,k,True))

    def test_no_replacement_for_unsupported_line(self):
        i=next(i for i,t in enumerate(TEST) if t[0]=="skip_three")
        self.assertEqual(verify(i,b" records[pivot::4]\n"),"pass")
        self.assertEqual(verify(i,b" records[pivot::3]\n"),"fail")
        self.assertEqual(verify(i,b" records[pivot::4]"),"unknown")
        self.assertEqual(verify(i,b" f(records)\n"),"unknown")

    def test_gate_needs_both_panels_and_both_seeds(self):
        a=q.prompt(GROUPS["fresh"][0])
        b=q.prompt(GROUPS["reserved"][0])
        c=q.prompt(GROUPS["composed"][0])
        good=compare({c},{a,b,c})
        self.assertTrue(gate([good,good]))
        self.assertFalse(gate([good]))
        self.assertFalse(gate([good,compare({c},{a,b})]))
        self.assertFalse(gate([good,compare({c},{b,c})]))

    def test_retry_route(self):
        for policy in ("mixed-17","mixed-101"):
            x,y=choices(policy,0,{"frozen":0,policy.replace("mixed","single"):5}).choices
            self.assertEqual((x.version,y.version,x.temperature,y.temperature),(0,5,0,0))
            self.assertEqual(x.prompt,y.prompt)
        with self.assertRaises(ValueError):
            choices("frozen",len(LISTS),{"frozen":0})
