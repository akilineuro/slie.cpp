from copy import deepcopy
import unittest

from experiments.crossed_repairs import ARMS, CELLS, panels, compare


class CrossedTests(unittest.TestCase):
    def test_one_change_at_a_time(self):
        tasks=panels()
        self.assertEqual(len({t.prompt for t in sum(tasks.values(),[])}),120)
        for ref,operands,wording,both in zip(*(tasks[k] for k in CELLS),strict=True):
            signature,rule=ref.prompt.split("\n",1)
            changed,new_rule=both.prompt.split("\n",1)
            self.assertNotEqual(signature,changed)
            self.assertNotEqual(rule,new_rule)
            self.assertEqual(operands.prompt,changed+"\n"+rule)
            self.assertEqual(wording.prompt,signature+"\n"+new_rule)
            self.assertEqual(len({t.name.split("__")[0] for t in (ref,operands,wording,both)}),1)

    def test_require_same_repair_in_every_cell(self):
        tasks=panels()
        metrics={arm:{k:dict(passed=[],correct=0,triples=0) for k in tasks} for arm in ARMS}
        for k in CELLS:
            metrics["varied"][k]=dict(passed=[t.name for t in tasks[k][:3]],correct=3,triples=1)
        result=compare(metrics,tasks)
        self.assertEqual(len(result["robust"]),3)
        self.assertTrue(all(result["wins"].values()))
        metrics["varied"]["both"]["passed"]=[t.name for t in tasks["both"][3:6]]
        metrics["common"]["math"]["passed"]=[tasks["math"][0].name]
        result=compare(metrics,tasks)
        self.assertEqual(result["robust"],[])
        self.assertEqual(result["losses"]["math"],[tasks["math"][0].name])
        altered=deepcopy(tasks)
        altered["operands"].reverse()
        with self.assertRaises(ValueError):
            compare(metrics,altered)


class RegressionTests(unittest.TestCase):
    def test_replay_only_proven_swap(self):
        from experiments.replay_regression import correction
        t=panels()["math"][2]
        a=dict(line=f" {t.left} - {t.right}",ended=True)
        b=dict(line=f" {t.left} ^ {t.right}",ended=True)
        self.assertEqual(correction(t,a,b),a["line"]+"\n")
        for base,bad in ((a,a),(b,a),(a,dict(b,ended=False)),
                         (a,dict(b,line=b["line"]+" # unexpected"))):
            with self.assertRaises(ValueError):
                correction(t,base,bad)

    def test_losses_keep_both_histories(self):
        from experiments.replay_regression import losses
        group=lambda *rows:dict(passed=rows)
        self.assertEqual(losses(group(1,2),group(2,3),group(2,4)),[1,3])

    def test_heldout_signatures(self):
        from experiments.replay_regression import holdout
        names=lambda groups:{t.prompt.splitlines()[0] for t in sum(groups.values(),[])}
        self.assertFalse(names(panels()) & names(holdout()))
        self.assertEqual(len({t.prompt for t in sum(holdout().values(),[])}),60)
