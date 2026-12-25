from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments"),str(ROOT/"python")]
try:
    from audit_token_gaps import parse
    from gap_transfer import select
finally:
    del sys.path[:3]


class Gaps(TestCase):
    cases = [dict(target=5,reference=3,prompt=2,history=[4])]
    row = dict(row=0,adapter="base",position=3,target=5,reference=3,predicted=3,
               rank=2,rival=3,nll=1.5,margin=-1,reference_gap=-1)

    def test_integrity(self):
        names = {"base":"base"}
        self.assertEqual(parse([self.row],self.cases,names)[0,"base"]["margin"],-1)
        for changes in (dict(row=-1),dict(position=2),dict(reference=2),dict(margin=float("nan")),
                        dict(nll=.2),dict(predicted=4),dict(reference_gap=0),dict(rank=1),
                        dict(rank=151937),dict(rival=5),dict(adapter="bad")):
            with self.assertRaises(ValueError):
                parse([{**self.row,**changes}],self.cases,names)
        for rows in ([],[self.row]*2):
            with self.assertRaises(ValueError):
                parse(rows,self.cases,names)

    def test_tie_order(self):
        names = {"base":"base"}
        tied = dict(self.row,margin=0,reference_gap=0)
        parse([tied],self.cases,names)
        with self.assertRaises(ValueError):
            parse([dict(tied,predicted=5,rank=1)],self.cases,names)
        parse([dict(tied,predicted=5,rank=1,rival=6,reference_gap=1)],self.cases,names)

    def test_screen(self):
        def row(role,wins):
            return dict(case=dict(role=role),wins=wins)
        cases = [row("loss",[100,200,250]),row("repair",[200,250,300]),row("repair",[300])]
        self.assertEqual(select(cases),200)
        with self.assertRaises(ValueError):
            select([*cases,row("loss",[100])])
