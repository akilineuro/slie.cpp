from collections import Counter
import unittest

from experiments.vocabulary import TRAIN,DEV,CONFIRM,OPS,evaluation,training,prior
from experiments.vocabulary_eval import compare


class VocabularyTests(unittest.TestCase):
    def test_fixed_training_budget(self):
        train=training()
        self.assertEqual(len(TRAIN),16)
        self.assertEqual(Counter(t.name.split("__")[1].split("_")[0] for t in train),{k:3 for k in TRAIN})
        self.assertEqual(Counter(t.target for t in train),{k:16 for k in OPS})
        for t,ref in zip(train,prior.groups()["diverse"],strict=True):
            self.assertEqual(t.prompt.splitlines()[0],ref.prompt.splitlines()[0])
            self.assertEqual(t.target,ref.target)

    def test_separated_signatures(self):
        self.assertTrue(TRAIN.keys().isdisjoint(DEV.keys()|CONFIRM.keys()))
        self.assertTrue(DEV.keys().isdisjoint(CONFIRM.keys()))
        seen=set()
        seen_args=set()
        for group in (training()+prior.groups()["replay"],
                      sum(evaluation("development").values(),[]),
                      sum(evaluation("confirmation").values(),[])):
            signatures={t.prompt.splitlines()[0] for t in group}
            args={a for t in group for a in (t.left,t.right)}
            self.assertFalse(signatures&seen or args&seen_args)
            seen.update(signatures)
            seen_args.update(args)
            self.assertEqual(len({t.prompt for t in group}),len(group))
            for j in range(0,len(group),3):
                triple=group[j:j+3]
                self.assertEqual(len({t.prompt.splitlines()[0] for t in triple}),1)
                self.assertEqual(len({t.target for t in triple}),3)

    def test_retention_gate(self):
        base=dict(correct=2,passed=["a","b"],triples=0,control=12)
        child=dict(correct=3,passed=["a","b","c"],triples=1,control=12)
        self.assertTrue(compare(base,child)["passed_gate"])
        self.assertFalse(compare(base,dict(child,control=11))["passed_gate"])
        self.assertFalse(compare(base,dict(child,triples=0))["passed_gate"])
        lost=compare(base,dict(child,passed=["a","c","d"]))
        self.assertFalse(lost["passed_gate"])
        self.assertEqual(lost["losses"],["b"])
        self.assertEqual(lost["wins"],["c","d"])

    def test_first_changed_token_and_repeat_tail(self):
        from experiments.vocabulary_losses import divergence
        a,b,c = [1,"61",None],[2,"62",None],[3,"63",None]
        loop = divergence([a,b], [a,c,c,[3,"63","length"]])
        self.assertEqual(loop, dict(index=1,frozen=b[:2],candidate=c[:2],
                                    run=3,repeated_to_end=True))
        self.assertFalse(divergence([a], [b,b,c])["repeated_to_end"])
        self.assertFalse(divergence([a], [a,b])["repeated_to_end"])
        self.assertIsNone(divergence([a,b], [a])["candidate"])
        self.assertIsNone(divergence([a], [[1,"61","stop"]])["index"])
