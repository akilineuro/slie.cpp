import tempfile
import time
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from slie_cpp.calibration import Calibration, Continuation, _Response
from slie_cpp.evaluation.engine import sha
from slie_cpp.planning_conflicts import _score, first_changes, forecast
from slie_cpp.planning_guards import PlanningBank
from slie_cpp.profile_inputs import advance, binding, initial


class Conflicts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        source = root / "base.gguf"
        source.write_bytes(b"base")
        self.profile = root / "profile"
        with zipfile.ZipFile(self.profile, "w") as f:
            f.comment = binding(advance(initial(sha(source)), (2,)), 1)
        self.plan = PlanningBank(
            "local",
            sha(source),
            sha(self.profile),
            ((2,),),
            1,
            time.time() + 120,
            True,
            2,
            True,
        )
        self.cal = Calibration(
            source, ("a",), "b", continuation=Continuation(10, "line")
        )
        encoded = ((1,) * 64, (2,), (1,) * 64 + (2,))
        self.options = {
            "reserved": ((9,),),
            "scope": "local",
            "authorize": lambda: True,
            "approved_inputs": self.cal.input_id(encoded),
        }
        for key in (
            "Engine",
            "scores",
            "_payload",
            "Calibration.encode",
            "Calibration.capture",
        ):
            p = patch("slie_cpp.planning_conflicts." + key)
            setattr(self, key.split(".")[-1], p.start())
            self.addCleanup(p.stop)
        self.encode.return_value = encoded
        self._payload.return_value = b"payload"
        line = _Response((3, 4, 5), (b"a", b"b", b"\n"), None, True)
        self.capture.return_value = {m: [line] for m in ("plain", "cached", "header")}
        self.base = [[(3, 3, 0.1), (4, 4, 0.1), (5, 5, 0.1)]]
        self.edited = [[(3, 3, 0.1), (4, 8, 1.1), (5, 9, 1.2)]]
        self.scores.side_effect = [self.base, self.edited, self.base, self.base]

    def trial(self, **options):
        return forecast(
            self.plan, self.cal, self.profile, {}, Path("."), **(self.options | options)
        )

    def test_only_first_divergence_and_cleanup(self):
        report, _ = self.trial()
        self.assertEqual(report["modes"]["plain"]["positions"], [1])
        self.assertEqual(report["modes"]["cached"]["positions"], [None])
        self.assertFalse(self.scores.call_args.args[0].exists())
        self.assertNotIn("passed", report)

    def test_reject_permissions_and_overlaps(self):
        for opts in (
            {"scope": "other"},
            {"authorize": lambda: False},
            {"approved_inputs": "wrong"},
            {"reserved": ((2, 7),)},
            {"reserved": ((1,) * 64,)},
            {"reserved": iter(())},
        ):
            with self.assertRaises(PermissionError):
                self.trial(**opts)
        self.capture.assert_not_called()
        self.scores.assert_not_called()

    def test_expired_parent_and_header_drift(self):
        self.capture.return_value["header"] = []
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.trial()
        self.plan = replace(self.plan, expires=0)
        with self.assertRaises(PermissionError):
            self.trial()
        self.scores.assert_not_called()

    def test_cutoff_is_explicit(self):
        for v in self.capture.return_value.values():
            v[0] = replace(v[0], stopped=False)
        report, _ = self.trial()
        self.assertEqual(report["modes"]["cached"]["unfinished"], [0])

    def test_invalid_forced_rows(self):
        rows = [([1], [3, 4, 5])]
        for baseline, proposal in (
            (self.edited, self.base),
            (self.base, []),
            (self.base, [self.edited[0][:-1]]),
        ):
            with self.assertRaises(ValueError):
                first_changes(rows, baseline, proposal)

    def test_native_batch_splitting(self):
        self.scores.side_effect = [self.base, self.edited]
        self.assertEqual(
            _score(None, [([1] * 33000, [3])] * 2, None, lambda: None),
            self.base + self.edited,
        )
        self.assertEqual(self.scores.call_count, 2)
