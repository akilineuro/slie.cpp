from collections import Counter
import unittest

from experiments.audit_instruction_transfer import classify,count
from experiments.probe_instruction_cues import CUES,evaluate,groups,q,transform


class InstructionTransfer(unittest.TestCase):
    def test_population(self):
        selected = groups()
        self.assertEqual(len(selected),36)
        prompts = set()
        for group in selected:
            self.assertEqual(classify(group),"descriptive")
            for t in group:
                self.assertEqual(transform(t,"original"),t)
                for key in CUES:
                    changed = transform(t,key)
                    self.assertEqual(changed[:4],t[:4])
                    if key=="hint":
                        self.assertTrue(changed[4].endswith(t[4]))
                    prompts.add(q.prompt(changed))
            for key in ("integer","bitwise"):
                self.assertEqual(len({transform(t,key)[4].split(".")[0] for t in group}),1)
        self.assertEqual(len(prompts),540)

    def test_invalid_groups(self):
        a,b,c = groups()[0]
        for group in ([a,b,b],[a,b,transform(c,"bitwise")],[b,a,c],
                      [a,b,(*c[:3],"renamed",c[4])]):
            with self.assertRaises(ValueError):
                classify(group)

    def test_semantic_transfer(self):
        group = groups()[0]
        rows = {}
        for task in group:
            for key in CUES:
                answer = group[1] if key=="original" else task
                rows[q.prompt(transform(task,key))] = dict(raw=q.canonical(answer).encode().hex(),nll=1.)
        stats = evaluate([group],rows)
        self.assertEqual(stats["original"]["correct"],1)
        self.assertEqual(stats["original"]["identical"],1)
        self.assertEqual(stats["named"]["wins"],2)
        self.assertEqual(stats["named"]["all_three"],1)
        changed = {q.prompt(t):rows[q.prompt(transform(t,"integer"))]|dict(nll=.75) for t in group}
        counts = Counter()
        count(counts,group,rows,changed)
        self.assertEqual((counts["wins"],counts["changed"],counts["lower_loss"]),(2,2,3))
        rows.popitem()
        with self.assertRaises(ValueError):
            evaluate([group],rows)
