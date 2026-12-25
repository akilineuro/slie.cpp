import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from count_layers import STAGES, summarize, trace
from count_layers_check import selection


class LayerChoices(unittest.TestCase):
    def test_contrast_and_bias(self):
        v = summarize([2,1,-1,-2,1,-1,-1,1])
        self.assertEqual((v["split"],v["ordered"],v["zero"],v["count"]),(1,3,1,1))
        self.assertEqual(v["bias"],0)
        self.assertEqual(v["contrast"],.5)
        self.assertEqual(summarize([0,0])["split"],0)
        for invalid in ([],[0],[1,float("nan")]):
            with self.assertRaises(ValueError):
                summarize(invalid)

    def test_disjoint(self):
        sample = list(range(24))+list(range(80,88))
        groups = selection(sample)
        self.assertEqual(sorted(sample+sum(groups,[])),list(range(144)))
        for bad in (sample[:-1],sample[:-1]+[86],sample[:-1]+[89],list(range(32))):
            with self.assertRaises(ValueError):
                selection(bad)

    def test_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"trace.tsv"
            header = "row position block stage left_id right_id left right gap\n".replace(" ","\t")
            data = [f"0\t4\t{d}\t{k}\t15\t42\t1\t3\t-2\n" for d,k in STAGES]
            def read(rows):
                dest.write_text(header+"".join(rows))
                return trace(dest,[[2,41,10,20,58,15,42]])
            self.assertEqual(len(read(data)[0]),50)
            for bad in (data[:-1],data+data[-1:],data[::-1],
                        [data[0].replace("-2","-1")]+data[1:],
                        [data[0].replace("42","43")]+data[1:]):
                with self.assertRaises(ValueError):
                    read(bad)
