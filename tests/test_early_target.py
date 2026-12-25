from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from early_target import insert
from early_target_eval import regression


class FirstUpdate(unittest.TestCase):
    def test_replay_preserves_training_order(self):
        head = b"keep-at-int4 1 1 7\n"*43
        tail = b"".join(f"span-at 1 1 7 {i}\n".encode() for i in range(16))
        extra = b"keep-at-int4 1 2 7 8\n"
        self.assertEqual(insert(head+tail,extra,1),head+extra+tail)
        for data,guards,count in ((head+tail,extra,2),(head+head,extra,1),
                                  (head+tail,tail,16),(head+tail,b"",0)):
            with self.assertRaises(ValueError):
                insert(data,guards,count)

    def test_distinguish_gains_and_retention(self):
        before = dict(losses=[30,70],gains=[33,34])
        after = dict(losses=[70,80],gains=[34,35])
        self.assertEqual(regression(before,after),dict(prevented=[30],persisted=[70],
                         introduced=[80],gains_kept=[34],gains_lost=[33],additional=[35]))
        for losses,gains in (([33],[]),([],[70]),([18,18],[]),([30],[30]),([15],[]),([],[144])):
            with self.assertRaises(ValueError):
                regression(before,dict(losses=losses,gains=gains))

    def test_teacher_after_divergence(self):
        from early_residuals import classify
        decisions = [(0,0,True,[1,8,9,0]),(0,1,True,[1,8,9,10,0])]
        records = [dict(row=i,position=i+1,target=i+9,predicted=11,rank=2) for i in range(2)]
        data = classify(decisions,records,[[[11]]])
        self.assertEqual(data,dict(masks=[[False,False]],first=[[0,0]],errors=2,complete=0))
        with self.assertRaises(ValueError):
            classify(decisions,records,[[[9]]])
        with self.assertRaises(ValueError):
            classify(decisions,records[:1],[[[11]]])
        decisions[0] = (0,0,False,[1,8,9,0])
        with self.assertRaises(ValueError):
            classify(decisions,records,[[[11]]])

    def test_accumulate_only_new_cases(self):
        from early_round import extend
        existing = [[35,3,18,15],[84,1,3447,37856]]
        new = [[24,4,23,15]]
        self.assertEqual(extend(existing,new),new+existing)
        for invalid in ([],new+new,existing[:1],[[35,4,18,8]]):
            with self.assertRaises(ValueError):
                extend(existing,invalid)
