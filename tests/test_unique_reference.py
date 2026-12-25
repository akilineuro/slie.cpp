from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from unique_reference import evaluate


class UniqueReference(unittest.TestCase):
    def setUp(self):
        self.panel = dict(tasks=["x","y"],lengths=[2,2])
        self.row = [[1,"20",None,2,4]]

    @patch("unique_reference.reference")
    def test_restore_supplemental_and_keep_tasks_separate(self,grade):
        alt = [[1,"20","stop",2,4]]
        grade.return_value = (dict(unique=["unsupported","pass","wrong"]),
                              dict(unique=[0]),dict(unique=[b"x",b"y",b"z"]))
        banks = dict(a=[self.row,self.row],b=[alt,self.row],c=[self.row,self.row])
        (marks,extra,lines),count = evaluate(self.panel,banks)
        self.assertEqual(count,3)
        self.assertEqual(extra,dict(a=[0],b=[],c=[0]))
        self.assertEqual(lines,dict(a=[b"x",b"z"],b=[b"y",b"z"],c=[b"x",b"z"]))
        self.assertEqual(marks["b"],["pass","wrong"])
        grade.assert_called_once_with(dict(tasks=["x","x","y"],lengths=[2,2,2]),
                                      dict(unique=[self.row,alt,self.row]))

    def test_bad_shape_or_alias(self):
        for banks in ({},dict(a=[self.row]),dict(a=[self.row,[[True,"20",None,2,4]]])):
            with self.assertRaises(ValueError):
                evaluate(self.panel,banks)

    @patch("unique_reference.reference")
    def test_bad_supplemental(self,grade):
        for indices in ([True],[0,0],[1],[2]):
            grade.return_value = (dict(unique=["unsupported","pass"]),dict(unique=indices),
                                  dict(unique=[b"x",b"y"]))
            with self.assertRaises(ValueError):
                evaluate(self.panel,dict(a=[self.row,self.row]))
