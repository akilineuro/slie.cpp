from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from verified_trace import VerifiedPanel


class TraceReuse(unittest.TestCase):
    def setUp(self):
        self.spec = dict(tasks=["x","y","z"],lengths=[4,5,4])
        self.rows = [[[1,"20",None,2,4]],[[2,"21",None,2,5]],[[1,"20",None,2,4]]]
        with patch("verified_trace.grade",return_value=({"parent":["pass","pass","wrong"]},None,None)):
            self.panel = VerifiedPanel(self.spec,self.rows)

    @patch("verified_trace.grade",return_value=({"full":["unsupported"]},None,None))
    def test_only_changed_and_immutable(self,grade):
        self.spec["tasks"][0] = "edited"
        self.rows[0][0][3] = 3
        self.assertEqual(self.panel.verify([1,0],[self.rows[1],self.rows[0]]),(["pass","unsupported"],1))
        grade.assert_called_once_with(dict(tasks=["x"],lengths=[4]),dict(full=[self.rows[0]]))

    @patch("verified_trace.grade",side_effect=ValueError("invalid trace"))
    def test_changed_metadata_requires_verification(self,grade):
        for j,v in enumerate((7,"01","stop",4,7)):
            token = self.rows[0][0].copy()
            token[j] = v
            with self.assertRaisesRegex(ValueError,"invalid trace"):
                self.panel.verify([0],[[token]])
        self.assertEqual(grade.call_count,5)

    def test_bad_ids_and_alias(self):
        for ids in ([False],[2],[0,0],[],[3]):
            with self.assertRaises(ValueError):
                self.panel.verify(ids,[self.rows[0]]*len(ids))
        self.rows[0][0][0] = True
        with self.assertRaises(ValueError):
            self.panel.verify([0],[self.rows[0]])
