from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    from audit_stride_cpu_reuse import inspect_attempt
finally:
    sys.path.remove(str(ROOT/"experiments"))


class Trace(TestCase):
    pieces = {1:(False,b" 42"),2:(False,b"\n"),3:(True,b"")}

    def test_accounting(self):
        raw = b" 42\n"
        self.assertEqual(inspect_attempt([raw.hex(),[1,2],17,16],17,16,self.pieces),(raw,2))
        self.assertEqual(inspect_attempt(["",[3],17,0],17,0,self.pieces),(b"",17))

    def test_reject(self):
        raw = b" 42\n".hex()
        for data in ([raw,[1,2],17,0],[raw,[1,2],18,16],[raw,[1,2,3],17,16],
                     [raw,[1],17,16],[raw,[1,3],17,16],[raw,[4,2],17,16]):
            with self.assertRaises(ValueError):
                inspect_attempt(data,17,16,self.pieces)
