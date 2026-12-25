"""Offline operator memory must not read target labels or train on evaluation rows."""
from dataclasses import replace
import unittest

from experiments.operator_memory import BANKS, CASES, REPLAY, TRAIN, Case, prepare, protocol, retrieve


class OperatorMemory(unittest.TestCase):
    def test_manifest(self):
        manifest = protocol()
        self.assertEqual(len(manifest["banks"]),6)
        self.assertEqual(len(CASES),104)
        self.assertIn(" -> int:",BANKS["typed"]["held_out"][0].prefix)
        self.assertIn("result =",BANKS["assignment"]["held_out"][0].prefix)
        labels = {c.name for c in TRAIN+REPLAY}
        for b in BANKS.values():
            self.assertTrue(labels.isdisjoint(c.name for c in b["held_out"]+b["retention"]))

    def test_label_independence_and_no_self_match(self):
        memory = TRAIN+REPLAY
        selected,queries = prepare(CASES,memory)
        changed = [replace(c,target="+" if c.target!="+" else "-") for c in CASES]
        alternative,new_queries = prepare(changed,memory)
        self.assertEqual(selected,alternative)
        self.assertEqual([c.prefix for c in queries],[c.prefix for c in new_queries])
        self.assertTrue(any(selected.values()))
        for c,q in zip(CASES,queries):
            self.assertNotEqual(c.name,selected[c.name])
            self.assertTrue(q.prefix.endswith(c.prefix))
            if selected[c.name] is None:
                self.assertEqual(c.prefix,q.prefix)
            else:
                source = next(x for x in memory if x.name==selected[c.name])
                self.assertEqual(q.prefix,f"{source.prefix} {source.target} {source.right}\n\n{c.prefix}")

    def test_ties_no_match_and_duplicate(self):
        a,b = Case("add_a","x","y","+"),Case("add_b","x","y","+")
        self.assertEqual(retrieve("add_c",[b,a]),a)
        self.assertEqual(retrieve("add_c",[a,b]),a)
        self.assertIsNone(retrieve("random",[a,b]))
        self.assertIsNone(retrieve(a.name,[a]))
        with self.assertRaises(ValueError):
            prepare([a],[b,b])

    def test_confirmation_frozen_and_disjoint(self):
        from experiments.confirm_memory import plan, PROBES, SEEDS
        labels = {str(seed):str(seed) for seed in SEEDS}
        manifest = plan(labels)
        self.assertEqual(len(manifest["checks"]),2)
        self.assertEqual(len(PROBES)-len(TRAIN),40)
        with self.assertRaises(ValueError):
            plan({"42":"one"})
        with self.assertRaises(ValueError):
            plan({str(seed):"one" for seed in SEEDS})
