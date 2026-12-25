from copy import deepcopy
import unittest

from experiments.alignment import DOMAIN, SPLITS, TRAIN, check, protocol
from experiments.run_alignment import compare


class AlignmentTest(unittest.TestCase):
    def test_domain(self):
        self.assertEqual(len(set(DOMAIN)),1040)
        manifest = protocol()
        self.assertEqual(sum(map(len,manifest["splits"].values())),44)
        for split,rows in SPLITS.items():
            for t in rows:
                self.assertTrue(check(t,t.answer))
                if t.kind=="up":
                    self.assertTrue(check(t,f"{t.x} + (-{t.x}) % {t.y}"))
                    self.assertFalse(check(t,f"({t.x} // {t.y} + 1) * {t.y}"))
        self.assertTrue(check(TRAIN[0],"-(-n // k) * k"))

    def test_invalid(self):
        for text in ["",None,"compile(n)","exec(n)","n.__class__","n ** k","n / k",
                     "True","n//0","n//(k-16)","n+(-n)%k; pass","n+(-n)%k\n",
                     "n+(-n)%k #note","("*66+"n"+")"*66,"n + (-n) % k + (0 * x)"]:
            self.assertFalse(check(TRAIN[0],text),text)

    def setUp(self):
        self.base,self.other = {},{}
        for split,rows in SPLITS.items():
            for i,t in enumerate(rows):
                ok = i>=2 or t.kind!="up"
                self.base[t.name] = dict(line=t.answer if ok else "",tokens=12,ended=True,ok=ok,nll=.5)
                self.other[t.name] = dict(line=t.answer,tokens=12,ended=True,ok=True,nll=.45)

    def test_gate(self):
        self.assertEqual(compare(self.base,self.other)["failures"],[])
        for split,rows in SPLITS.items():
            changed = deepcopy(self.other)
            changed[rows[-1].name].update(line="",ok=False)
            self.assertIn(split+" lost answers",compare(self.base,changed)["failures"])

    def test_gate_rejects_bad_measurements(self):
        for bad in [dict(nll=float("nan")),dict(ended=False),dict(line="n"),dict(tokens=25)]:
            changed = deepcopy(self.other)
            changed[TRAIN[0].name].update(bad)
            with self.assertRaises(ValueError):
                compare(self.base,changed)

    def test_counterexamples(self):
        from experiments.audit_alignment import witness
        self.assertEqual(witness(TRAIN[0],"(n+k-1)//k"),(1,2,1,2))
        self.assertEqual(witness(TRAIN[0],"round(n / k) * k"),(1,2,0,2))
        with self.assertRaises(ValueError):
            witness(TRAIN[0],TRAIN[0].answer)
        with self.assertRaises(ValueError):
            witness(TRAIN[0],"other(n)")

    def test_score_order(self):
        from experiments.audit_alignment import check_scores
        text = "row\tposition\tadapter\ttarget\tnll\n0\t1\tbase\t2\t0.2\n0\t2\tbase\t3\t0.8\n"
        args = ([[1,1,2,3]],{"base":"base"})
        self.assertEqual(check_scores(text,*args),{"base":[.5]})
        for invalid in (text.replace("0.8","nan"),text.replace("base","other"),
                        text.replace("0\t2","0\t1"),text+text,text.split("0\t2")[0]):
            with self.assertRaises(ValueError):
                check_scores(invalid,*args)


class TransferTest(unittest.TestCase):
    def test_correct_and_invalid_slices(self):
        from experiments.transfer_alignment import BANKS, verify
        selectors = ["1:",":-1","::-1","::2","1::2","1:-1",":2","-2:"]
        for i,task in enumerate(BANKS["sequences"]):
            for j,sel in enumerate(selectors):
                self.assertEqual(verify(task,f" items[{sel}]"),i==j)
            for invalid in ("items[::0]","items[x:]","items.__class__","items[1]",
                            "items[1:]+items[:1]","items[1:] #","other[1:]","items[items:]"):
                self.assertFalse(verify(task,invalid))

    def test_independent_prompts(self):
        from experiments.transfer_alignment import BANKS
        tasks = sum(BANKS.values(),[])+sum(SPLITS.values(),[])
        self.assertEqual(len(set(t.prompt for t in tasks)),68)
        self.assertEqual(len(set(t.name for t in tasks)),68)
