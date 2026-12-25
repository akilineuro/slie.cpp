import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from paired_asymmetric_eval import align, screen, serialize


class Asymmetric(unittest.TestCase):
    def test_boundaries(self):
        prompts = [[101,i] for i in range(16)]
        answers = [list(range(6 if i%2 else 8)) for i in range(16)]
        rows = [b"guard\n"]*19
        rows.extend(serialize(["keep-at-int4",2,2,*p,0]) for p in prompts)
        rows.extend(serialize(["keep-at-int4",2,6,*p,*range(7)]) for p in prompts[::2])
        rows.extend(serialize(["span-at",2,4,*p,*range(6 if i%2 else 4)]) for i,p in enumerate(prompts))
        decisions = align(b"".join(rows),prompts,answers)
        self.assertEqual(len(decisions),112)
        self.assertEqual(sum(train for _,_,train,_ in decisions),48)
        for k in (19,35,43,44,58):
            bad = rows.copy()
            bad[k] = bad[k][:-2]+b"9\n"
            with self.assertRaises(ValueError):
                align(b"".join(bad),prompts,answers)

    def test_screen(self):
        a = ["wrong"]*16+["pass"]*127+["unsupported"]
        b = ["pass"]*144
        self.assertTrue(screen(a,b,[143],[])["passed"])
        for k in (0,1,16,79,80,142,143):
            after = b.copy()
            after[k] = "wrong"
            self.assertFalse(screen(a,after,[143],[])["passed"])
