from pathlib import Path
import struct
import tempfile
import unittest

from slie_cpp.row_audit import verify_intervals


class RowAudit(unittest.TestCase):
    def test_exact_zero_control_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b = Path(tmp)/"a",Path(tmp)/"b"
            def row(scale,peak):
                return struct.pack("<e32b",scale,peak,*([0]*31))
            original,update = row(.25,-127),row(.25,127)
            a.write_bytes(b"GG"+original*3+b"tail")
            b.write_bytes(b"GG"+original+update+original+b"tail")
            self.assertEqual(verify_intervals(a,b,2,34,[1])["changed"],[1])
            for x,y in ((a,a),(b,a)):
                with self.assertRaises(ValueError):
                    verify_intervals(x,y,2,34,[2])
            for invalid in (row(.25,126),row(.25,-128),row(-0.,0),row(float("inf"),127),
                            row(.5,0),row(0.,127)):
                b.write_bytes(b"GG"+original+invalid+original+b"tail")
                for x,y in ((a,b),(b,a)):
                    with self.assertRaises(ValueError):
                        verify_intervals(x,y,2,34,[1])
            b.write_bytes(b"GG"+original+update+original+b"fail")
            with self.assertRaises(ValueError):
                verify_intervals(a,b,2,34,[1])

    def test_parent_identity_and_allowed_rows_derived_from_tokens(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from slie_cpp.row_audit import verify_export,sha
        with tempfile.TemporaryDirectory() as tmp,patch("slie_cpp.Engine") as engine:
            a,b = Path(tmp)/"a",Path(tmp)/"b"
            def row(sign):
                return struct.pack("<e32b",.25,127*sign,*([0]*31))
            a.write_bytes(b"H"+row(1)*2)
            b.write_bytes(b"H"+row(1)+row(-1))
            layout = SimpleNamespace(output_tensor="head",hidden=32,vocab=2,tied_output=False,
                tensors={"head":SimpleNamespace(offset=1,bytes=68,shape=(32,2),dtype="Q8_0")})
            engine.return_value.__enter__.return_value.model_layout.return_value = layout
            report = verify_export(a,b,sha(a),sha(b),[1,1])
            self.assertEqual(report["control"],sha(a))
            self.assertEqual(report["changed"],[1])
            for invalid in ([0],[1,2],[],[True],[-1]):
                with self.assertRaises(ValueError):
                    verify_export(a,b,sha(a),sha(b),iter(invalid))
            with self.assertRaises(ValueError):
                verify_export(a,b,sha(b),sha(a),[1])
            layout.tied_output = True
            with self.assertRaises(ValueError):
                verify_export(a,b,sha(a),sha(b),[1])
