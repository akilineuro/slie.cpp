import time
import unittest
from unittest.mock import patch

from slie_cpp.window_preview import bind_rows, compare, evaluate, validate


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.records = [dict(x=[1], y=[3,4,5],selected=2)]
        self.data = dict(plan="a"*64,expires=time.time()+60,
                         groups=dict(plain=self.records,header=[dict(x=[2],y=[4],selected=None)]))

    def test_only_first_divergence_counts(self):
        report = compare(self.records,[[(3,3,0.),(4,9,1.),(5,9,1.)]])
        self.assertEqual((report["first"],report["interior"],report["missed"],report["selected"]),
                         (0,1,1,0))
        self.assertFalse(report["passed"])
        with self.assertRaises(ValueError):
            compare(self.records,[[(3,3,0.)]])

    def test_all_positions_bound_to_trainer(self):
        self.records[0]["selected"] = "all"
        rows = [dict(x=[1,3,4][:j+1], target=t, guard="profile") for j,t in enumerate([3,4,5])]
        self.assertEqual(bind_rows(self.data, rows[::-1]), validate(self.data))
        for bad in (rows[:-1], rows + rows[:1], rows[:2]+[dict(rows[2],target=6)]):
            with self.assertRaises(ValueError):
                bind_rows(self.data, bad)
        self.data["groups"]["header"][0]["selected"] = 0
        with self.assertRaises(ValueError):
            bind_rows(self.data, rows)

    def test_serial_header_veto(self):
        ok = [[(t,t,0.) for t in self.records[0]["y"]]]
        with patch("slie_cpp.window_preview.scores",side_effect=[ok,[[(4,4,0.)]],ok,[[(4,7,1.)]]]):
            report = evaluate(None,None,self.data,"preview")
        self.assertFalse(report["passed"])
        self.assertEqual(report["schedules"]["serial"]["header"]["first"],1)

    def test_binding_and_expiry(self):
        with self.assertRaises(PermissionError):
            validate(dict(self.data,expires=0))
        for bad in (dict(x=[],y=[5],selected=0),dict(x=[2],y=[5],selected=0),
                    dict(x=[8],y=[1]*9,selected=None),dict(x=[8],y=[1],selected=1)):
            with self.assertRaises(ValueError):
                validate(dict(self.data,groups={**self.data["groups"],"plain":[bad]}))
        with patch("slie_cpp.window_preview.scores") as scorer:
            with self.assertRaises(PermissionError):
                evaluate(None,None,self.data,None,authorize=lambda:False)
            scorer.assert_not_called()
