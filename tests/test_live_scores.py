from types import SimpleNamespace
import unittest

from experiments.live_scores import Observed, decision
from experiments.score_precision import check_score


class LiveScoreTests(unittest.TestCase):
    def test_nonmonotone_token_order(self):
        case=dict(target=6,other=4,prefix=[123])
        rows=[(123,[0.,0.,0.]),(6,[9.,8.,2.])]
        got=decision(case,rows,[6,3,4])
        self.assertEqual(got,dict(target=9.,other=2.,margin=7.,token=6))
        check_score(case,got)
        for bad in (dict(margin=0),dict(margin=6),dict(token=4),dict(target=float("inf")),
                    dict(other=float("nan")),dict(target=True)):
            with self.assertRaises(ValueError):
                check_score(case,dict(got,**bad))
        for changes in (dict(prefix=[]),dict(prefix=[124]),dict(prefix=[123,6])):
            with self.assertRaises(ValueError):
                decision(dict(case,**changes),rows,[6,3,4])
        with self.assertRaises(ValueError):
            decision(case,rows,[4,3,6])

    def test_partial_or_inconsistent_events(self):
        for values,token,n in (((1.,),1,1),((2.,1.),2,1),((float("nan"),2.),3,1),((1.,2.),2,2)):
            event=SimpleNamespace(id=9,token=token,generated=n,logits=values)
            fake=SimpleNamespace(tick=lambda **kwargs:[event],_submit=lambda:9)
            observer=Observed(fake,[1,2])
            observer._submit()
            with self.assertRaises(ValueError):
                observer.tick()
