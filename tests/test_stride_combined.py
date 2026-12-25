from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from stride_combined_eval import check_margins, difference, token_metrics


class CombinedEvaluation(unittest.TestCase):
    def test_paired_difference(self):
        a = ["pass","wrong","unsupported"]+["wrong"]*125
        b = ["unsupported","wrong","pass"]+["wrong"]*125
        self.assertEqual(difference(a,b),dict(gains=[18],losses=[16]))
        for bad in (a[:-1],a+["pass"],["bad"]+a[1:]):
            with self.assertRaises(ValueError):
                difference(a,bad)

    def test_remaining_and_forgotten(self):
        rows = [(0,i,i<3,[]) for i in range(112)]
        before = {i:(2 if i<3 else 1,1.,0.) for i in range(112)}
        after = {i:(2 if i in (2,91) else 1,.25,0.) for i in range(112)}
        scores = dict(parent=before,child=after)
        self.assertEqual(token_metrics(rows,scores)["child"],dict(remaining=[2],lost=[91],nll=.25))
        before[4] = (2,1.,0.)
        with self.assertRaises(ValueError):
            token_metrics(rows,scores)
        del before[4]
        with self.assertRaises(ValueError):
            token_metrics(rows,scores)

    @patch("stride_combined_eval.examples",return_value=[[1,3,7,8]])
    def test_margin_binding(self,_):
        header = "row\tadapter\tposition\ttarget\treference\tmargin\n"
        line = "1\ta\t1\t7\t8\t0.2\n"
        rows = [(0,0,False,[]),(1,0,True,[1,3,7,8])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"scores.tsv"
            path.write_text(header+line)
            check_margins(path,"a",rows,[.2])
            for text in ("",line*2,line.replace("a","b"),line.replace("7","6"),line.replace(".2",".1")):
                path.write_text(header+text)
                with self.assertRaises(ValueError):
                    check_margins(path,"a",rows,[.2])
