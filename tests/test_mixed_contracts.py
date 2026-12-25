import ast
import itertools
import unittest

from experiments import mixed_contracts as mixed
from experiments import paired_contracts as paired
from experiments.mask_constants import prove


class ContractGridTests(unittest.TestCase):
    def test_signatures(self):
        mixed.validate()
        self.assertEqual((len(mixed.PAST),len(mixed.FRESH),len(mixed.ALL)),(548,96,644))
        for original in paired.ORIGINAL:
            for c in paired.CONDITIONS:
                variant=paired.paired(original,c)
                fn=ast.parse(variant.prompt+" 0").body[0]
                self.assertEqual(fn.name,original.name)
                self.assertEqual([a.arg for a in fn.args.args],[original.left,original.right])
                for ann in [fn.returns,*[a.annotation for a in fn.args.args]]:
                    if c.endswith("_int"):
                        self.assertEqual(ann.id,"int")
                    else:
                        self.assertIsNone(ann)
                if c=="step":
                    self.assertEqual(variant.prompt,original.prompt)
                if c=="mask":
                    contract=mixed.trainer.prev.Contract(original.name,original.left,original.right,original.target)
                    self.assertEqual(variant.prompt,contract.prompt)

    def test_matrix_failures(self):
        with self.assertRaises(ValueError):
            paired.summarize({"base":{},"targeted":{}})
        with self.assertRaises(ValueError):
            mixed.judge({}, {}, {})
        t=paired.ALL[0]
        with self.assertRaises(ValueError):
            paired.verify(t,dict(line=paired.exp.answer(t),ended=True,tokens=6,ok=False))

    def test_training_requires_two_precision_modes(self):
        raw={k:{t.name:dict(line=f" {t.left} & {t.right}",ended=True)
                for t in mixed.trainer.TRAIN} for k in ("q8","float")}
        for mode in raw:
            raw[mode].update({t.name:dict(line=f" sum({t.left} ^ {t.right})",ended=True)
                              for t in mixed.CANDIDATES})
        self.assertEqual(sum(map(len,mixed.select(raw).values())),16)
        for t in mixed.CANDIDATES[:5]:
            raw["float"][t.name]["ended"]=False
        with self.assertRaises(ValueError):
            mixed.select(raw)


class LiteralTests(unittest.TestCase):
    def setUp(self):
        self.t=paired.ALL[0]

    def check(self,formula):
        return prove(self.t,dict(line=formula,ended=True))

    def test_unbounded_constants(self):
        for bits in (4,8,16,32,64,128,256,512):
            mask=(1<<bits)-1
            result=self.check(f"(before_bits ^ after_bits) & {hex(mask)}")
            self.assertEqual(result["status"],"wrong")
            self.assertEqual(result["expected"],1<<bits)
            self.assertEqual(result["got"],0)
        for s in ("(before_bits ^ after_bits) | 0",
                  "(before_bits | after_bits) - (before_bits & after_bits)",
                  "(before_bits ^ after_bits) & ~0"):
            self.assertEqual(self.check(s)["status"],"correct")

    def test_exact_and_unsupported(self):
        for s in ("before_bits - after_bits","before_bits + after_bits","func()","a.b","True",
                  "before_bits - -after_bits","~"*257,"(before_bits ^ after_bits).bit_count()"):
            self.assertEqual(self.check(s)["status"],"unsupported")
        self.assertEqual(prove(self.t,dict(ended=False,line="0"))["status"],"unfinished")

    def test_compare_with_small_integer_arithmetic(self):
        for literal in (0,1,3,7,16,31,255):
            for symbol,op in (("&",int.__and__),("|",int.__or__),("^",int.__xor__)):
                verdict=self.check(f"(before_bits ^ after_bits) {symbol} {literal}")
                expected=all(op(x^y,literal)==x^y for x,y in itertools.product(range(-4,4),repeat=2))
                self.assertEqual(verdict["status"]=="correct",expected)
                if not expected:
                    x,y=verdict["x"],verdict["y"]
                    self.assertEqual(verdict["got"],op(x^y,literal))
                    self.assertNotEqual(verdict["got"],x^y)


class TokenSupportTests(unittest.TestCase):
    def test_sparse_output_checks(self):
        from experiments.first_token_check import edited_tokens
        import hashlib
        from pathlib import Path
        import struct
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.slie"
            def verify(values,tag=b"SLIEPOS2",alpha=2.0):
                data=struct.pack("<8sIIIf",tag,2,3,2,alpha)+bytes(96)+struct.pack("<10f",1,0,0,1,*values)
                digest=hashlib.sha256(data).digest()
                path.write_bytes(data+digest)
                return edited_tokens(path,"00"*32,digest.hex())
            good=[1,0,0,0,0,1]
            self.assertEqual(verify(good),[0,2])
            for invalid in ([1,1,0,0,0,0],[1,0,0,0,1,0],[0]*6,[1,0,0,0,0,-1]):
                with self.assertRaises(ValueError):
                    verify(invalid)
            with self.assertRaises(ValueError):
                verify(good,tag=b"SLIEPOS1")
            with self.assertRaises(ValueError):
                verify(good,alpha=1.0)


class GateTests(unittest.TestCase):
    def test_wrong_witness_bank_or_value(self):
        rows={k:{t.name:dict(line=f" {t.left} & {t.right}",ended=True)
                 for t in mixed.trainer.TRAIN} for k in ("q8","float")}
        for mode in rows:
            rows[mode].update({t.name:dict(line=" 0",ended=True) for t in mixed.CANDIDATES})
        selected=mixed.select(rows)
        fake={b:{"base":rows["q8"]} for b in ("cpu","metal")}
        scores={k:{t.name:1.0 for t in mixed.FRESH} for k in ("base","mixed","targeted")}
        with self.assertRaisesRegex(ValueError,"unmatched repair names"):
            mixed.judge(fake,scores,dict(selected,primary=selected["transfer"]))
        witness=next(iter(selected["step_primary"].values()))
        witness["q8"]["got"]=99
        with self.assertRaisesRegex(ValueError,"witness mismatch"):
            mixed.judge(fake,scores,selected)
