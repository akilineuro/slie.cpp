from collections import Counter
import unittest

from experiments.continuation import groups,check,continuation,TEMPLATES
from experiments.continuation_scores import summarize
from slie_cpp.deployment import _check_sequence_fit


class ContinuationTests(unittest.TestCase):
    def test_verified_triples_and_disjoint_signatures(self):
        seen=set()
        for name,tasks in groups().items():
            signatures=Counter(t.prompt.splitlines()[0] for t in tasks)
            self.assertEqual(set(signatures.values()),{3})
            self.assertFalse(seen.intersection(signatures))
            seen.update(signatures)
            for t in tasks:
                self.assertTrue(check(t,continuation(t).strip()))
                if name in TEMPLATES:
                    self.assertTrue(check(t,f"({t.right} {t.target} {t.left})"))
                    self.assertFalse(check(t,f"{t.left} + {t.right}"))
        self.assertEqual(len(seen),36)

    def test_teacher_scores_validate_order_and_count(self):
        text=("row\tposition\tadapter\ttarget\tpredicted\tnll\n"
              "0\t1\tbase\t3\t3\t0.1\n0\t1\tfit\t3\t3\t0.1\n"
              "0\t2\tbase\t4\t5\t1.5\n0\t2\tfit\t4\t4\t0.2\n")
        def report(table):
            return summarize(table,[[1,2,3,4]],["train"],dict(base="base",answer="fit"))
        results=report(text)
        self.assertEqual(results["base"]["train"]["exact"],0)
        self.assertEqual(results["base"]["train"]["first"],1)
        self.assertEqual(results["answer"]["train"]["exact"],1)
        self.assertAlmostEqual(results["answer"]["train"]["nll"],.15)
        for bad in ("nan","-1"):
            with self.assertRaises(ValueError):
                report(text.replace("0.2",bad))
        with self.assertRaises(ValueError):
            report(text.replace("fit","other"))

    def test_trainer_report_requires_all_positions_and_finite_margins(self):
        data=dict(min_guard_margin="1",initial_nll="1",training_nll=".2",
                  dual_precision="1",positive_margin="1",sequence_rank="3",
                  targets="12",guarded_targets="8",protected_targets="8",
                  max_protected_logit_drift="0")
        _check_sequence_fit(data,6,4)
        _check_sequence_fit(dict(data,unit_gap="1"),6,4,unit_gap=True)
        with self.assertRaises(RuntimeError):
            _check_sequence_fit(data,6,4,unit_gap=True)
        with self.assertRaises(RuntimeError):
            _check_sequence_fit(dict(data,unit_gap="1"),6,4)
        for key in data:
            missing=data.copy()
            del missing[key]
            with self.assertRaises(RuntimeError):
                _check_sequence_fit(missing,6,4)
        for key,value in (("targets","6"),("guarded_targets","4"),("protected_targets","4"),
                          ("sequence_rank","33"),("min_guard_margin","inf"),("initial_nll","inf"),
                          ("training_nll","nan"),("training_nll","1"),("max_protected_logit_drift","1e-9")):
            with self.assertRaises(RuntimeError):
                _check_sequence_fit({**data,key:value},6,4)
