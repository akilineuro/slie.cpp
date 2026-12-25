from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from stride_replay_bank import tasks, disjoint
from stride_replay import guards
from stride_replay_eval import compare_replay


class VerifiedReplay(unittest.TestCase):
    def test_disjoint(self):
        rows = list(tasks())
        self.assertEqual(len(rows),64)
        disjoint(rows,[])
        for conflict in (rows[0],rows[0][:4]+["other"],rows[1][:4]+[rows[0][-1]]):
            with self.assertRaises(ValueError):
                disjoint([rows[0]],[conflict])
        with self.assertRaises(ValueError):
            disjoint(rows+rows[:1],[])

    def test_exact_tokens_and_budget(self):
        prompts = [[10,11],[12]]
        bank = [[[1],[2],[3]],[[4]]]
        data,n = guards(prompts,bank,[0,1])
        self.assertEqual(n,4)
        self.assertEqual(data.split(),b"keep-at-int4 2 2 10 11 1 2 keep-at-int4 1 1 12".split())
        for ids in ([],[1,0],[0,0],[-1],[2]):
            with self.assertRaises(ValueError):
                guards(prompts,bank,ids)
        bank[0] = [[1]]*289
        self.assertEqual(guards(prompts,bank,[0])[1],289)
        with self.assertRaises(ValueError):
            guards(prompts,bank,[0,1])

    @patch("stride_replay_eval.grade")
    def test_semantic_and_exact_retention(self,grade):
        grade.return_value = (dict(parent=["pass","pass","wrong"],child=["pass","wrong","pass"]),
                              {},dict(parent=[b"a",b"b",b"c"],child=[b"x",b"c",b"d"]))
        result = compare_replay({}, {}, [0,1])
        self.assertEqual(result["child"],dict(correct=2,changed=[0,1],lost=[1]))
        with self.assertRaises(ValueError):
            compare_replay({}, {}, [0])
