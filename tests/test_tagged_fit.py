from collections import Counter
from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"experiments")]
try:
    import tagged_fit
    from tagged_retention import changed
finally:
    sys.path.remove(str(ROOT/"experiments"))


class TaggedFit(TestCase):
    def test_unique_verified_inputs(self):
        grades = [dict(int4="pass",int8="pass",fp32="pass") for _ in range(19)]
        grades[18].update(int4="unsupported",int8="wrong")
        chosen = tagged_fit.choose(grades,{0,1})
        self.assertEqual(Counter(f for _,f in chosen),dict(int4=4,int8=6,fp32=6))
        self.assertEqual(len({i for i,_ in chosen}),16)
        self.assertTrue(all(i>=2 and grades[i][f]=="pass" for i,f in chosen))
        self.assertEqual(chosen[5],[18,"fp32"])
        self.assertEqual(chosen,tagged_fit.choose(grades,{1,0}))

    def test_shortage(self):
        with self.assertRaises(ValueError):
            tagged_fit.choose([dict(int4="pass",int8="wrong",fp32="pass")]*20,set())
        with self.assertRaises(ValueError):
            tagged_fit.choose([dict(int4="pass",int8="pass",fp32="pass")]*16,{9})

    def test_first_changed_position(self):
        self.assertEqual(changed([2,5,7],[2,6,7]),2)
        self.assertEqual(changed([2,5,7],[2,5]),3)
        self.assertEqual(changed([2,5],[2,5,7]),3)
        self.assertIsNone(changed([2,5],[2,5]))

    def test_fresh_prompts(self):
        cases = list(tagged_fit.fresh())
        self.assertEqual(len({x[-1] for x in cases}),32)
        self.assertFalse(set(x[-1] for x in cases)&set(x[-1] for x in tagged_fit.prior.old.held()))
        self.assertTrue(all(len([t for t in cases if t[:2]==[mode,step]])==2
                            for mode in ("head","tail","drop","clip") for step in (3,5,7,9)))
