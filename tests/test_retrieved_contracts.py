import unittest
from dataclasses import replace

from experiments import retrieved_contracts as rc
from experiments import demo_names as names


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.train=rc.vocab.training()
        self.index=rc.Index(self.train)

    def test_fixture_integrity(self):
        t=self.train[0]
        for examples in ([],[t,t],[rc.Case(t.name,"other",t.right,t.target,t.prompt)],[replace(t,target="+")]):
            with self.assertRaises(ValueError):
                rc.Index(examples)
        with self.assertRaises(ValueError):
            self.index.rank(t.prompt+" 0")

    def test_calibration_and_misses(self):
        self.assertEqual(rc.calibrate(self.index),dict(coverage=6,cutoff=.5,gap=.25))
        for group in ("opposite","arithmetic"):
            for t in rc.groups()[group]:
                self.assertIsNone(self.index.retrieve(t.prompt,.5,.25))
        unknown=rc.make("f","x","y","unknown",("{}",("quux","xyz","zyx")))[0]
        self.assertIsNone(self.index.retrieve(unknown.prompt,.5,.25))

    def test_ambiguous(self):
        tasks=rc.make("f","x","y","tie",("Choose {}",("red","blue","pink")))
        index=rc.Index(tasks[:2])
        self.assertIsNone(index.retrieve(tasks[2].prompt,0,.01))

    def test_exact_match_ignores_argument_spelling(self):
        for task in rc.groups()["arguments"]:
            match=self.index.retrieve(task.prompt,1,1)
            self.assertEqual(match.target,task.target)
            self.assertNotEqual(match.left,task.left)

    def test_counterbalance(self):
        variants=names.variants(dict(config=rc.calibrate(self.index)))
        previous={t.prompt for t in self.train+rc.calibration()+sum(rc.groups().values(),[])}
        for key,batch in variants["bare"].items():
            for i,t in enumerate(batch):
                self.assertNotIn(t.prompt,previous)
                previous.add(t.prompt)
                for arm in ("same","different"):
                    prompt=variants[arm][key][i].prompt
                    self.assertTrue(prompt.endswith(t.prompt))
                    demo=prompt[:-len(t.prompt)]
                    self.assertEqual(t.left in demo,arm=="same")
                    self.assertIn(" "+t.target+" ",demo)
