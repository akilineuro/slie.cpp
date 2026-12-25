import unittest
from experiments.contract_transfer import BANKS, GROUPS, divergence, validate
from experiments.mask_semantics import classify, signature, retention


class ContractTests(unittest.TestCase):
    def test_pairs(self):
        validate()
        for key in BANKS:
            for suffix in ("","_controls"):
                for bare,spec in zip(GROUPS["bare_"+key+suffix],GROUPS[key+suffix],strict=True):
                    self.assertEqual(bare.prompt,spec.prompt.splitlines()[0]+"\n    return")
                    self.assertEqual(bare.target,spec.target)

    def test_truth_tables(self):
        formulas={"(a | b) & ~(a & b)":lambda a,b:a^b,
                  "(b & a) | (a & b)":lambda a,b:a&b,
                  "(a & b) | (a ^ b)":lambda a,b:a|b,
                  "(a & b) ^ a":lambda a,b:a&~b,
                  "~(a | b)":lambda a,b:~(a|b)}
        for text,oracle in formulas.items():
            table=signature(text,"a","b")
            for a in range(-8,8):
                for b in range(-8,8):
                    value=sum(((table>>(2*((a>>j)&1)+((b>>j)&1)))&1)<<j for j in range(5))
                    self.assertEqual(value,oracle(a,b)&31)

    def test_reject(self):
        for text in ("a & c","a ** b","a and b","a | b # fake","f(a)","a[b]","a | 1",
                     "a\nb","a ^","", "a if b else b","~"*256+"a"):
            self.assertIsNone(signature(text,"a","b"))
        case=GROUPS["primary"][0]
        self.assertEqual(classify(case,dict(ended=False,line=" left_mask ^ right_mask"))["status"],"unfinished")

    def test_counterexample_and_loss(self):
        t=GROUPS["transfer_controls"][0]
        bad=classify(t,dict(ended=True,line="(before_bits & after_bits) ^ before_bits"))
        self.assertEqual(bad["status"],"wrong")
        self.assertNotEqual(bad["expected_bit"],bad["got_bit"])
        self.assertEqual(bad["expected_bit"],bad["x"]&bad["y"])
        good=dict(status="correct")
        r=retention(dict(a=good,b=bad,c=bad),dict(a=bad,b=good,c=good))
        self.assertEqual(r,dict(wins=["b","c"],losses=["a"],retained=False))
        with self.assertRaises(ValueError):
            retention({"a":good},{})

    def test_divergence(self):
        t=GROUPS["primary"][0]
        ref=dict(ids=[1,2,3,4],operator=1)
        for pieces,stage in [((" left_mask"," ^"," right_mask","\n"),"exact"),
                             ((" right_mask"," ^"," left_mask","\n"),"before"),
                             ((" left_mask"," &"," right_mask","\n"),"operator"),
                             ((" left_mask"," ^"," left_mask","\n"),"after")]:
            ids={" left_mask":1," ^":2," right_mask":3,"\n":4," &":5}
            events=[[ids[x],x.encode().hex(),None] for x in pieces]
            row=dict(line="".join(pieces[:-1]),ended=True,tokens=4,ok=stage in ("exact","before"))
            self.assertEqual(divergence(t,row,events,ref)["stage"],stage)
            with self.assertRaises(ValueError):
                divergence(t,row,events[:-1],ref)
            with self.assertRaises(ValueError):
                divergence(t,dict(row,ok=not row["ok"]),events,ref)
