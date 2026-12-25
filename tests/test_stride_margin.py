from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from stride_margin import GRID, FLOOR, choose, read_scores


class MarginSelection(unittest.TestCase):
    def test_nonmonotone(self):
        scores = {a:[1,1,FLOOR-.001] for a in GRID}
        self.assertIsNone(choose(scores))
        scores[750] = [1,1,1]
        scores[125] = [1,FLOOR,2]
        self.assertEqual(choose(scores),125)

    def test_incomplete_or_invalid_even_after_first_success(self):
        scores = {a:[1,1,1] for a in GRID}
        del scores[1000]
        with self.assertRaises(ValueError):
            choose(scores)
        for values in ([1,1],[1,1,float("nan")],[1,float("inf"),1],[True,1,1]):
            with self.assertRaises(ValueError):
                choose({**scores,1000:values})

    def test_score_alignment(self):
        header = "row adapter position target reference predicted rank rival margin".split()
        fields = "0 abc 2 19 15 19 1 21 0.3".split()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"batch.tsv"
            def parse(values):
                path.write_text("\t".join(header)+"\n"+"\t".join(values)+"\n")
                return read_scores(path,{"abc":25},[[1,42,43,19,15]])
            self.assertEqual(parse(fields),{25:[.3]})
            for i,value in enumerate(["1","unknown","3","22","16","20","2","19","-1"]):
                with self.assertRaises(ValueError):
                    parse(fields[:i]+[value]+fields[i+1:])
