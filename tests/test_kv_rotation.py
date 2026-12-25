import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.kv_rotation import BACKENDS, FORMATS, order, parse


class CacheRotation(unittest.TestCase):
    def test_equal_order(self):
        for backend in BACKENDS:
            groups = [[fmt for n,b,fmt in order() if n==i and b==backend] for i in range(3)]
            for values in (*groups,*zip(*groups,strict=True)):
                self.assertCountEqual(values,FORMATS)

    def test_csv(self):
        header = "run,prompt_tokens,decode_tokens,prompt_ms,decode_ms,prompt_tps,decode_tps\n"
        valid = "1,256,32,512,250,500,128\n"
        self.assertEqual(parse(header+valid)["decode_tps"],"128")
        for text in ("",valid*2,valid.replace("256","257"),valid.replace("512","-512"),
                     valid.replace("500","501"),valid.replace("128","inf"),valid.replace("250","nan")):
            with self.assertRaises(ValueError):
                parse(header+text)
