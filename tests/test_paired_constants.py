from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
import audit_paired_constants as a
import audit_constant_returns as r


class PairedConstants(unittest.TestCase):
    def test_conflicting_values(self):
        answers = [" 137.\n"]*24
        flags, result = a.scores(answers,(284,137))
        self.assertEqual(sum(flags),12)
        self.assertEqual(result["initial"],12)
        self.assertEqual(result["other"],12)
        self.assertEqual(result["wrong"],12)
        self.assertEqual(result["first"],6)
        with self.assertRaises(ValueError):
            a.scores(answers[:-1],(284,137))

    def test_exact_return(self):
        for answer, result in ((" 137\n","literal"), (" LIMIT\n","reference"),
                               (" 137","unfinished"), (" 137.\n","other"), (" OTHER\n","other"),
                               (" 0137\n","other"), (" 27\n","wrong"),
                               (" 137 + error()\n","other"), (" LIMIT; pass\n","other")):
            self.assertEqual(r.line_kind(answer,"LIMIT",137),result)

    def test_limit_and_binding(self):
        pair = r.PAIRS[0]
        answers = [f" {key}\n" for key,_,_ in r.cases(pair)]
        results, stats = r.score(dict(answers=answers,absent=[" 4.\n"]*4),pair)
        self.assertEqual(sum(results["functional"]),16)
        self.assertEqual(sum(results["literal"]),0)
        self.assertEqual(stats["unsupported_claims"],4)
        with self.assertRaises(ValueError):
            r.score(dict(answers=answers,absent=[]),pair)

    def test_invalid_trace(self):
        rows = [dict(facts=[[key,i+1,v] for key,v in zip(a.NAMES,pair)],
                     drain=dict(active=0,reserved=0,queued=0,resident=0),active=a.c.BASE,
                     route=[""]*24, results={arm:dict(bare=[""]*12,context=[""]*24,
                     controls=[""]*13) for arm in a.ARMS}) for i,pair in enumerate(a.PAIRS)]
        fits = [dict(parent_id=parent,adapter_id=digest,steps=20,examples=count,initial_nll=2,training_nll=1)
                for parent,digest,count in ((a.c.BASE,"1"*64,4),("1"*64,"2"*64,8))]
        self.assertEqual(len(a.audit(fits,rows)),12)
        for mutate in (lambda x:x[1]["facts"][0].__setitem__(1,0),
                       lambda x:x[0]["route"].pop(),
                       lambda x:x[1]["drain"].update(resident=1),
                       lambda x:x[3]["results"]["reader"]["context"].__setitem__(0,"drift"),
                       lambda x:x[2]["results"]["initial"]["controls"].pop()):
            altered = deepcopy(rows)
            mutate(altered)
            with self.assertRaises(ValueError):
                a.audit(fits,altered)

    def test_line_budget(self):
        from audit_return_budget import classify, decode
        self.assertEqual(classify(" 137 # explanation\n", "LIMIT",137,True),"literal")
        self.assertEqual(classify(" 137 # unfinished", "LIMIT",137,True),"unfinished")
        self.assertEqual(classify(" LIMIT # note\n", "LIMIT",137,False),"other")
        self.assertEqual(classify(" 137.0 # note\n", "LIMIT",137,True),"other")
        self.assertEqual(classify(" 12 # 137\n", "LIMIT",137,True),"wrong")
        self.assertEqual(decode(["31"]*9,"1"*8),("1"*8,"1"*9))
        with self.assertRaises(ValueError):
            decode(["31"]*9,"1"*7)

    def test_repair_only_failed_literal_lines(self):
        from return_repair import verified
        from audit_return_repair import literal
        from return_divergence import divergence
        rows = [("X",123,"q")]*3
        self.assertEqual(verified(rows,[" 123\n", " 124\n", " 123 #"] ),[("q"," 123\n")]*2)
        self.assertTrue(literal(" 123\nmore",123))
        for bad in (" 123", " 1234\n", " 0123\n", " 123.\n", " 123 # x\n"):
            self.assertFalse(literal(bad,123))
        self.assertEqual(divergence(" 123 #"," 123\n"),4)
        self.assertEqual(divergence([10,11,12],[10,20,21]),1)
        with self.assertRaises(ValueError):
            divergence([1],[1,2])
