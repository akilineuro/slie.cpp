from dataclasses import replace
import unittest

from experiments.repair_rename import decision, pairs
from experiments.fallback_tasks import banks


class RenameTests(unittest.TestCase):
    def test_match_by_text_and_target(self):
        tasks = sum(banks().values(), [])[:12]
        renamed = [replace(t,prompt=t.prompt.replace("def ","def other_",1)) for t in tasks]
        groups = dict(source=tasks,renamed=renamed[::-1])
        self.assertEqual(list(pairs(groups)),list(zip(tasks,renamed)))
        for bad in (tasks[0],renamed[1],replace(renamed[0],prompt=renamed[0].prompt+" ")):
            with self.assertRaises(ValueError):
                list(pairs(dict(groups,renamed=[bad,*renamed[1:]])))

    def test_xor_margin_and_full_winner(self):
        ids = {"^":1,"&":2,"|":3}
        row = dict(score_1="2.25",score_2="1.2",score_3="3.5",predicted="3")
        self.assertEqual(decision(row,ids)["xor_margin"],-1.25)
        for change in (dict(score_1="nan"),dict(predicted="4"),dict(predicted="2")):
            with self.assertRaises(ValueError):
                decision(dict(row,**change),ids)
