import unittest

from experiments.operator_guard import CASES,FRESH,JOBS,LINES,TASKS,check_line,line_report,protocol


class GuardTrial(unittest.TestCase):
    def test_manifest(self):
        manifest=protocol()
        self.assertEqual(len(CASES),254)
        self.assertEqual(len(manifest["lines"]),40)
        self.assertEqual(len(FRESH["held_out"]),8)
        self.assertTrue({c.name for c in CASES}.isdisjoint({t.name for t in TASKS}))

    def test_operator_grammar(self):
        for t in LINES:
            self.assertTrue(check_line(t,f" {t.left}{t.target}{t.right}"))
            self.assertTrue(check_line(t,f"({t.right} {t.target} {t.left})"))
        t=LINES[0]
        for bad in ("", "left_mask & right_mask", "left_mask ^ left_mask",
                    "right_mask ^ left_mask + 0", "right_mask ^ left_mask # trailing",
                    "left_mask ^ right_mask\npass", "left_mask ^ call(right_mask)",
                    "x^y", "left_mask ^ right_mask"+" "*130):
            self.assertFalse(check_line(t,bad))

    def test_complete_lines_required(self):
        outputs={k:{t.name:dict(line="",ok=False,ended=False,tokens=24) for t in TASKS}
                 for k in ("base",*JOBS)}
        first=LINES[0].name
        outputs["base"][first]=dict(line="left_mask ^ right_mask",ok=True,ended=True,tokens=5)
        outputs["guard"][first]["line"]="left_mask ^ right_mask"
        report=line_report(outputs)
        self.assertEqual(report["xor"]["guard"]["losses"],[first])
        outputs["guard"][first]["ok"]=True
        with self.assertRaises(ValueError):
            line_report(outputs)
        del outputs["guard"][first]
        with self.assertRaises(ValueError):
            line_report(outputs)
