from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from paired_trace_grade import PairedPanel, Verdict
from trace_crossover import groups


class PairedTraceTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(tasks=["first","second","third"],lengths=[3,4,5])
        self.rows = [[[i,"20",None,2,3+i]] for i in range(3)]
        with patch("paired_trace_grade.grade",return_value=(
                {"sample":["wrong","unsupported","pass"]},{"sample":[1]},
                {"sample":[b"bad",b"other",b"ok"]})):
            self.panel = PairedPanel(self.spec,self.rows)

    @patch("paired_trace_grade.grade",side_effect=AssertionError)
    def test_identical_rows_reorder(self,_):
        values,count = self.panel.verify([1,2,0],[self.rows[i] for i in (1,2,0)])
        self.assertEqual(count,3)
        self.assertEqual(values,(Verdict("unsupported",True,b"other"),
                                 Verdict("pass",False,b"ok"),Verdict("wrong",False,b"bad")))

    @patch("paired_trace_grade.grade",return_value=(
        {"sample":["unsupported","pass"]},{"sample":[0]},{"sample":[b"maybe",b"fixed"]}))
    def test_changed_rows_independent_of_prior_grade(self,grade):
        self.spec["tasks"][2] = "edited"
        self.rows[0][0][1] = "21"
        self.rows[2][0][2] = "stop"
        results,hits = self.panel.verify([1,2,0],[self.rows[i] for i in (1,2,0)])
        grade.assert_called_once_with(dict(tasks=["third","first"],lengths=[5,3]),
                                      dict(sample=[self.rows[2],self.rows[0]]))
        self.assertEqual(hits,1)
        self.assertEqual(results,(self.panel.parent[1],Verdict("unsupported",True,b"maybe"),
                                  Verdict("pass",False,b"fixed")))

    def test_bad_input(self):
        for ids in ([],[True],[-1],[3],[0,0]):
            with self.assertRaises(ValueError):
                self.panel.verify(ids,[self.rows[0]]*len(ids))
        with self.assertRaises(ValueError):
            PairedPanel(self.spec,self.rows[:1])
        with self.assertRaises(ValueError):
            self.panel.verify([0,1],self.rows[:1])

    @patch("paired_trace_grade.grade",return_value=(
        {"sample":["pass"]},{"sample":[0]},{"sample":[b"invalid"]}))
    def test_supplemental_cannot_override_primary(self,_):
        with self.assertRaises(ValueError):
            self.panel.verify([0],[self.rows[1]])

    def test_change_grid(self):
        cases = list(groups([0]*64,[1,0]*32))
        self.assertEqual(len(cases),36)
        for n in range(9):
            selected = [ids for _,k,ids in cases if k==n]
            self.assertEqual(len(set(sum(selected,[]))),32)
            for ids in selected:
                self.assertEqual(sum(i%2==0 for i in ids),n)
        with self.assertRaises(ValueError):
            list(groups([1]*64,[1]*64))
