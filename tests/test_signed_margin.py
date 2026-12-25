import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

from experiments import confirm_signed as confirm
from experiments import signed_margin as trial


class SignedTests(unittest.TestCase):
    def test_restricted_calls(self):
        task=confirm.BitSum("ones","bits")
        for expr in ["sum(bits)","bits.count(1)"]:
            self.assertTrue(confirm.verify(task,expr))
        for expr in ["bits.count(True)","bits.count('1')","sum(other)","sum(bits,1)",
                     "sum(bits) or f()","sum(bits[:])","bits.count(1,2)","x"*129,"("]:
            self.assertFalse(confirm.verify(task,expr))
        self.assertFalse(trial.check(trial.SumCase("total","bits"),"bits.count(1)"))

    def test_isolate_negative_feature(self):
        data=b"SLIESGN1"+struct.pack("<IIIf",2,3,2,2)+bytes(96)
        data+=struct.pack("<10f",2,3,4,5,1,0,0,0,0,-1)
        digest=hashlib.sha256(data).digest()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.slie"
            path.write_bytes(data+digest)
            out=confirm.ablate(path,digest.hex(),2)
            self.assertEqual(out[120:128],data[120:128])
            self.assertEqual(out[128:136],bytes(8))
            self.assertEqual(out[136:-32],data[136:])
            self.assertEqual(hashlib.sha256(out[:-32]).digest(),out[-32:])
            with self.assertRaises(ValueError):
                confirm.ablate(path,digest.hex(),1)
            path.write_bytes(data+bytes(32))
            with self.assertRaises(ValueError):
                confirm.ablate(path,digest.hex(),2)

    def test_missing_evidence(self):
        scores={k:{t.name:0 for t in trial.FRESH} for k in ("base",*trial.ARMS)}
        with self.assertRaisesRegex(ValueError,"invalid selection"):
            trial.decide({"cpu":{},"metal":{}},scores,{})
        with self.assertRaisesRegex(ValueError,"coverage"):
            confirm.judge({},scores)
