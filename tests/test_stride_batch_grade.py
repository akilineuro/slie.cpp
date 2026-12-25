from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from stride_batch_grade import grade, transfer
from count_replay_eval import grade as reference


class BatchVerifier(unittest.TestCase):
    def setUp(self):
        self.spec = dict(tasks=[(mode,2,left,"qty","") for mode,left in (
            ("head","rows"),("drop","rows"),("head","items"),("head","rows"))],lengths=[1]*4)
        self.bank = {"trial":[[[1]]]*4,"repeat":[[[1]]]*4}

    @patch.object(transfer,"vocabulary",return_value={})
    @patch.object(transfer,"line",return_value=b" rows[:qty:2]\n")
    def test_semantics_and_trace_validation(self,line,_):
        actual = grade(self.spec,self.bank)
        self.assertEqual(line.call_count,8)
        self.assertEqual(actual,reference(self.spec,self.bank))
        self.assertEqual(actual[0]["trial"],["pass","wrong","unsupported","pass"])

    @patch.object(transfer,"vocabulary",return_value={})
    @patch.object(transfer,"line",return_value=b" rows[:qty:2]\n")
    def test_bad_names_and_truncated_panels(self,line,_):
        self.spec["tasks"][0] = ("head",2,"len","qty","")
        with self.assertRaises(ValueError):
            grade(self.spec,self.bank)
        with self.assertRaises(ValueError):
            grade(self.spec,{"short":[[[1]]]})

    @patch.object(transfer,"vocabulary",return_value={})
    @patch.object(transfer,"line",return_value=b" [rows[i] for i in range(0, qty, 2)]\n")
    def test_supplemental_pass_stays_separate(self,line,_):
        actual = grade(self.spec,self.bank)
        self.assertEqual(actual,reference(self.spec,self.bank))
        self.assertEqual(actual[0]["trial"],["unsupported"]*4)
        self.assertEqual(actual[1]["trial"],[0,3])

    @patch.object(transfer,"vocabulary",return_value={})
    @patch.object(transfer,"line")
    def test_distinct_lines_and_modes(self,line,_):
        spec = dict(tasks=[(mode,3,"rows","qty","") for mode in ("head","tail","clip","drop")],
                    lengths=[1]*4)
        answers = [b" rows[:qty:3]\n",b" rows[len(rows)-qty::3]\n",
                   b" rows[:len(rows)-qty:3]\n",b" rows[qty::3]\n"]
        line.side_effect = (answers+answers[::-1])*2
        actual = grade(spec,self.bank)
        self.assertEqual(actual,reference(spec,self.bank))
        self.assertEqual(actual[0]["trial"],["pass"]*4)
        self.assertEqual(actual[0]["repeat"],["wrong"]*4)
