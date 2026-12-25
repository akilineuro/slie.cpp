import hashlib
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

from experiments import operator_release as trial
from slie_cpp.deployment import Candidate


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)/"fixture"
        data = bytes(128)
        digest = hashlib.sha256(data).digest()
        path.write_bytes(data + digest)
        self.c = Candidate(path, digest.hex(), trial.BASE, trial.SCOPE, 0, ())

    def evaluate(self, regression=None, mismatch=False, mutate=False, correct=()):
        def measure(case, ids, path=None):
            ok = (case.target != "^" or case in correct) if path is None else case != regression
            return dict(ok=ok, prediction=case.target if ok else "", nll=0.5 if path else 1.)
        def shadow(model, candidate, refs):
            self.assertEqual(len(refs), 40)
            if mutate:
                candidate.path.write_bytes(b"changed")
            return dict(candidate_ms=list(range(40, 0, -1)), peak_bytes=4096,
                        mismatches=["different"] if mismatch else [])
        with patch.object(trial, "probes", return_value=(lambda c: [], measure)), \
                patch.object(trial, "shadow", shadow):
            return trial.evaluate(None, None, self.c, {})

    def test_evidence(self):
        e = self.evaluate()
        self.assertTrue(e.confirmation_passed and e.shadow_passed)
        self.assertEqual((e.net_wins, e.lost_cases, e.p95_ms), (6, 0, 38))
        self.assertFalse(self.evaluate(mismatch=True).shadow_passed)

    def test_confirmation_independent(self):
        e = self.evaluate(trial.CONFIRM["retention"][0])
        self.assertEqual(e.lost_cases, 0)
        self.assertFalse(e.confirmation_passed)

    def test_binding(self):
        for changes in (dict(parent="1"*64), dict(scope="other"), dict(digest="1"*64)):
            with self.assertRaises(ValueError):
                trial.evaluate(None, None, replace(self.c, **changes), {})
        with self.assertRaisesRegex(ValueError, "changed"):
            self.evaluate(mutate=True)

    def test_positive_net_gain_cannot_hide_losses(self):
        for bank in trial.BANKS.values():
            for group in ("train", "held_out"):
                case = bank[group][0]
                e = self.evaluate(regression=case, correct=(case,))
                self.assertGreater(e.net_wins, 0)
                self.assertGreater(e.repaired_cases, 0)
                self.assertEqual(e.lost_cases, 0)
                self.assertEqual(e.training_losses, int(group=="train"))
                self.assertEqual(e.held_out_losses, int(group=="held_out" and bank is trial.SPLITS))
                self.assertFalse(e.confirmation_passed)

    def test_saturated_confirmation_cannot_establish_gain(self):
        e = self.evaluate(correct=trial.CONFIRM["held_out"])
        self.assertGreater(e.net_wins, 0)
        self.assertEqual(e.held_out_losses, 0)
        self.assertFalse(e.confirmation_passed)
