import unittest
from experiments import multi_witness as trial


class WitnessTests(unittest.TestCase):
    def test_matched_disjoint_holdouts(self):
        panels=trial.panels()
        fresh=sum(panels.values(),[])
        self.assertEqual(len({t.prompt for t in fresh}),144)
        names=lambda tasks:{t.prompt.split("(")[0] for t in tasks}
        self.assertFalse(names(fresh)&names(trial.discovery()))
        for original,wording,operands,both in zip(*(panels[k] for k in ("same","wording","operands","both")),strict=True):
            self.assertEqual(len(names([original,wording,operands,both])),1)
            self.assertEqual(original.left,wording.left)
            self.assertEqual(operands.left,both.left)
            self.assertNotEqual(original.left,operands.left)
            self.assertEqual(original.target,both.target)
            self.assertNotEqual(original.prompt,wording.prompt)

    def test_exclude_newline_and_precision_disagreement(self):
        pair=[[481,6306]]
        self.assertTrue(trial.isolated(dict(q8=pair,float=pair)))
        for misses in ([],pair+[[271,198]],[[6306,481]],[[481,198]]):
            self.assertFalse(trial.isolated(dict(q8=pair,float=misses)))
            self.assertFalse(trial.isolated(dict(q8=misses,float=pair)))

    def test_signed(self):
        t=trial.discovery()[0]
        x,y=t.left,t.right
        self.assertTrue(trial.signed(t,dict(ended=True,line=f" ({x} - {y})")))
        for line in (f"{y}-{x}",f"{x}^{y}",f"{x}-{x}",f"abs({x}-{y})","1","("):
            self.assertFalse(trial.signed(t,dict(ended=True,line=line)))

    def test_changed_failures(self):
        def record(text):
            return dict(group=dict(rows=dict(task=dict(ok=False,line=text)),traces=dict(task=[text])))
        change=trial.delta(record("a"),record("b"))
        self.assertEqual(change["gains"]+change["losses"],[])
        self.assertEqual(change["changed_failures"],[dict(group="group",name="task",before="a",after="b")])

    def test_invalid_split(self):
        for n in (0,2):
            with self.assertRaises(ValueError):
                trial.old.train(None,None,[[],[]],n)

    def test_transfer_requires_both_improvements(self):
        scores={arm:{k:dict(subtraction=[],triples=0) for k in trial.panels()}
                for arm in ("single","multi")}
        scores["multi"]["same"].update(subtraction=["ok"],triples=1)
        scores["multi"]["both"].update(subtraction=["ok"])
        scores["multi"]["wording"].update(triples=1)
        self.assertEqual(trial.transfer_gains(scores),dict(same=True,operands=False,wording=False,both=False))
