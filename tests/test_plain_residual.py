from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from plain_residual_fit import assemble
from plain_residual_eval import history, token_report


class ResidualStudy(unittest.TestCase):
    def test_partition_and_replay(self):
        body = b"keep-at-int8 1 1 8\n"*19
        extra = [b"keep-at-int4 1 1 4\n",b"keep-at-int4 1 1 5\n"]
        args = (body,extra,[[7]],[[1,2,3,4]])
        self.assertEqual(assemble(*args,[[True,False,False,True]]),
            body+b"".join(extra)+b"keep-at-int4 1 1 7\nkeep-at-int4 1 4 7 1 2 3\nspan-at 1 2 7 1 2 3\n")
        with self.assertRaises(ValueError):
            assemble(*args,[[True]*4])
        with self.assertRaises(ValueError):
            assemble(body,extra[:1],[[1]],[[2]],[[False]])

    def test_loss_and_rank_are_independent(self):
        rows = [(i//7,i%7,i<6,[]) for i in range(112)]
        a = {k:(2 if k<6 else 1,1.,0.) for k in range(112)}
        b = {k:(2 if k in (1,8) else 1,.5,0.) for k in range(112)}
        table = dict(parent=a,child=b)
        info = dict(initial_nll="1",training_nll=".5")
        report = token_report(rows,table,info)
        self.assertEqual(report["child"]["remaining"],[[0,1]])
        self.assertEqual(report["child"]["lost"],[8])
        with self.assertRaises(ValueError):
            token_report(rows,table,dict(info,training_nll=".4"))
        del b[111]
        with self.assertRaises(ValueError):
            token_report(rows,table,info)

    def test_history_excludes_training(self):
        grades = {k:["wrong"]*144 for k in ("original","parent","child")}
        grades["original"][0] = grades["original"][16] = "pass"
        grades["parent"][17] = grades["child"][17] = "pass"
        result = history(grades,{k:[] for k in grades},16)
        self.assertEqual(result.primary_losses,(16,))
        self.assertFalse(result.passed)

    def test_unreached_error(self):
        from plain_residual_diagnose import diagnose
        rows = [(0,0,True,[1,8,11,0]),(0,1,True,[1,8,11,12,0])]
        bank = [[[13]]]+[[] for _ in range(15)]
        records = [dict(predicted=13,rank=2,margin=-.5,row=i,position=1+i,target=11+i,reference=0)
                   for i in range(2)]
        result = diagnose(rows,records,bank)
        self.assertEqual(result["direct_errors"],1)
        self.assertEqual([v["reached"] for v in result["targets"]],[True,False])
        records[0]["margin"] = .2
        with self.assertRaises(ValueError):
            diagnose(rows,records,bank)
