from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"experiments")]
try:
    import precision_transfer as transfer
finally:
    sys.path.remove(str(ROOT/"experiments"))


class PrecisionTransfer(TestCase):
    def test_first_differing_token(self):
        divergence = transfer.fit.divergence
        self.assertEqual(divergence([8,1],[8,1,4,7,2],[4,6,3]),["fit",7,8,1,4])
        self.assertEqual(divergence([1],[1,2],[4]),["fit",2,1])
        for ids,correct,response in [([1],[2,3],[4]),([1],[1,2],[2]),([1],[1,2,3],[2])]:
            with self.assertRaises(ValueError):
                divergence(ids,correct,response)

    def test_grade_changes(self):
        self.assertEqual(transfer.changes(["pass","wrong","unsupported","pass"],
                                          ["unsupported","pass","pass","pass"]),
                         dict(before=2,after=3,gains=[1,2],losses=[0],unsupported=1))
        with self.assertRaises(ValueError):
            transfer.changes(["pass"],[])

    def test_cancelled_line(self):
        pieces = {2:(False,b"x"),3:(False,b"\n#"),4:(True,b"")}
        a = [2,"78",None,2048,2096]
        b = [3,"0a23",None,2048,2096]
        end = [4,"","stop",2048,2096]
        self.assertEqual(transfer.line([a,b],pieces,2096),b"x\n")
        self.assertEqual(transfer.line([a,end],pieces,2096),b"x")
        for bad in [[a],[a,b,end],[end,end],[a,[3,"0a",None,2048,2096]],
                    [[2,"78",None,2047,2096],b],[a,[3,"0a23",None,2048,2097]]]:
            with self.assertRaises(ValueError):
                transfer.line(bad,pieces,2096)

    def test_bank(self):
        held = list(transfer.fit.held())
        self.assertEqual(len({t[-1] for t in held}),32)
        self.assertEqual({t[1] for t in held},{3,5,7,9})
