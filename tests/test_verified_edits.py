from contextlib import closing
from unittest import TestCase

from test_rolling_retries import Engine
from slie_cpp.verified_edits import first_lines


def grade(i,line):
    return {b"yes\n":"pass",b"?\n":"unknown"}.get(line,"fail")


class VerifiedEdits(TestCase):
    def test_selection(self):
        calls = []
        def propose(i,line):
            calls.append(i)
            return {1:b"yes\n",2:b"?\n",3:b"bad\n",4:None}[i]
        e = Engine()
        items = ["yes\n","no\n","fail\n","fail\n","no\n","?\n","unfinished"]
        rows = sorted(first_lines(e,items,width=4,verify=grade,propose=propose,
                      alternative=lambda i:(1,"yes\n" if i==2 else "still-wrong\n")),
                      key=lambda x:x.generation.index)
        self.assertEqual(sorted(calls),[1,2,3,4])
        self.assertEqual([x.line for x in rows],[b"yes\n"]*3+[b"fail\n",b"no\n",b"?\n",b"unfinished"])
        self.assertEqual(rows[1].generation.line,b"no\n")
        self.assertEqual([x.generation.accepted for x in rows],[False,False,True,False,False,False,False])
        self.assertEqual([x.edit for x in rows],[None,b"yes\n"]+[None]*5)
        self.assertEqual(len(e.submitted),10)
        self.assertFalse(e.pending)

    def test_rejected_edit_without_alternative(self):
        x, = first_lines(Engine(),["no\n"],width=1,verify=grade,propose=lambda i,line:b"?\n")
        self.assertEqual(x.line,b"no\n")
        self.assertIsNone(x.edit)

    def test_invalid_edit_cancels_neighbors(self):
        for value in ("ok\n",b"lost",b"yes\nnext",b"yes\n\n",b" "*4096+b"\n"):
            e = Engine()
            with self.assertRaises(ValueError):
                list(first_lines(e,["no\n","longer\n"],width=2,verify=grade,propose=lambda i,line:value))
            self.assertFalse(e.pending)

    def test_bad_recheck_cleans_up(self):
        e = Engine()
        with self.assertRaises(ValueError):
            list(first_lines(e,["no\n","longer\n"],width=2,verify=lambda i,line:
                "fail" if line==b"no\n" else True,propose=lambda i,line:b"yes\n"))
        self.assertFalse(e.pending)

    def test_close_mid_batch(self):
        e = Engine()
        with closing(first_lines(e,["no\n","more\n"],width=2,verify=grade,
                     propose=lambda i,line:b"yes\n")) as stream:
            self.assertEqual(next(stream).line,b"yes\n")
        self.assertFalse(e.pending)


class EditAudit(TestCase):
    @staticmethod
    def verify_row(row,mode,states,edit=None):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
        try:
            from audit_bounds_live import validate
        finally:
            sys.path.pop(0)
        return validate(row,mode,2100,[b"bad\n",b"yes\n"][:len(states)],states,edit)

    def test_rewind_accounting(self):
        row = dict(ids=[[1,2],[2,3]],line=b"yes\n".hex(),accepted=True,edited=False,
                   lengths=[2100,2100],cache=[2048,2099])
        self.assertEqual(self.verify_row(row,"reuse",["wrong","pass"]),(55,True))
        with self.assertRaises(ValueError):
            self.verify_row(row,"fresh",["wrong","pass"])
        for state in ("pass","unsupported"):
            with self.assertRaises(ValueError):
                self.verify_row(row,"reuse",[state,"pass"])
        with self.assertRaises(ValueError):
            self.verify_row(row,"reuse",["wrong","wrong"])

    def test_no_retry_after_edit(self):
        row = dict(ids=[[1]],line=b"yes\n".hex(),accepted=False,edited=True,
                   lengths=[2100],cache=[2048])
        self.assertEqual(self.verify_row(row,"retry",["wrong"],b"yes\n"),(52,True))
        with self.assertRaises(ValueError):
            self.verify_row(row,"retry",["wrong"],b"other\n")
