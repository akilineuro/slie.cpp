from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_retries import select
from experiments.slice_trial import oracle,examples,panel,q
from experiments.audit_slice import alternate
from slie_cpp.slice_checks import parse,verify


def row(raw):
    return {"raw":raw.hex(),"generated":[1,2]}


class SliceTests(unittest.TestCase):
    def test_reference_forms(self):
        forms={"drop_tail":"xs[:len(xs)-k]","tail":"xs[len(xs)-k:]",
               "left":"xs[k:]+xs[:k]","right":"xs[-k:]+xs[:-k]",
               "reverse_head":"xs[:k][::-1]+xs[k:]",
               "reverse_tail":"xs[:len(xs)-k]+xs[len(xs)-k:][::-1]",
               "skip":"xs[k::2]","back":"xs[:k][::-1]",
               "stride":"xs[:k:2]","flip":"xs[k:][::-1]"}
        for op,form in forms.items():
            with self.subTest(op=op):
                def expected(n,k):
                    self.assertEqual(oracle(op,n,k),alternate(op,n,k))
                    return oracle(op,n,k)
                self.assertEqual(verify("xs","k",f" {form}\n".encode(),expected,limit=64).status,"pass")

    def test_empty_suffix(self):
        result=verify("xs","k",b" xs[-k:]\n",lambda n,k:oracle("tail",n,k))
        self.assertEqual(result.witness,(1,0,(),(0,)))

    def test_dynamic_errors(self):
        for line in (b" xs[::k]\n",b" xs[k%len(xs):]\n"):
            self.assertEqual(verify("xs","k",line,lambda n,k:()).witness,(0,0,(),None))

    def test_reject(self):
        for line in (b" __import__(xs)\n",b" [x for x in xs]\n",b" xs.real\n",b" xs # ok\n",
                     b" xs[0]\n",b" xs[:True]\n",b" xs[:65]\n",b" xs[:len(k)]\n",
                     b" xs[:]\x00\n",b" xs[:]",b"xs\n",b" xs\n"+b"x"*4096,
                     b" xs"+b"+xs"*25+b"\n",b" xs[\n",b" xs;pass\n",b" xs[::f()]\n"):
            with self.subTest(line=line[:30]):
                self.assertEqual(verify("xs","k",line,lambda n,k:()).status,"unsupported")

    def test_invalid_host(self):
        for name in ("len","k","class","__debug__","x.y"):
            with self.assertRaises(ValueError):
                parse(name,"k",b" xs\n")
        for bad in ([],(0,),(True,)):
            with self.assertRaises(ValueError):
                verify("xs","k",b" xs\n",lambda n,k:bad)
        with self.assertRaises(ValueError):
            verify("xs","k",b" xs\n",lambda n,k:(),limit=65)
        with self.assertRaises(ValueError):
            parse("xs","k",b" xs\n")(3,4)

    def test_retries(self):
        task=panel("fit")[-1]
        wrong=b" items[k:]\n"
        good=b" items[k:][::-1]\n"
        for raw in (good,b" unsupported()\n"):
            self.assertEqual(select(task,row(raw),None),raw)
        self.assertEqual(select(task,row(wrong),[row(wrong)]),wrong)
        self.assertEqual(select(task,row(wrong),[row(wrong),row(good+b"extra")]),good)

    def test_training_filter(self):
        keys=list(map(q.prompt,panel("fit")))
        base={p:row(b" unavailable\n") for p in keys}
        base[keys[-1]]=row(b" items\n")
        base[keys[-2]]=row(b" items[:k:2]\n")
        trial=base.copy()
        trial[keys[-1]]=row(b" items[k:][::-1]\nextra")
        trial[keys[0]]=row(b" items[:len(items)-k]\n")
        self.assertEqual(examples(base,[trial]),({keys[-1]:" items[k:][::-1]\n"},{keys[-2]:[1,2]}))
