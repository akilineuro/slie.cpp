"""Test the effect of an additional verified decision during joint fitting."""
import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import numpy as np

from slie_cpp.internal_debug import Decoder, NoImprovement, fit


class ContextGraph:
    """One feature shared with a prior skill and one possible compensation."""
    w = {"matrix":mx.zeros((1,2))}
    margin = Decoder.margin

    def logits(self, changes, tokens):
        x,y = changes.get("matrix", self.w["matrix"])[0]
        if tokens[-1] == 1:
            score = x - 0.1
        elif tokens[-1] == 2:
            score = (0.2 if len(tokens) == 1 else -0.2) + (y-x)
        else:
            score = 0.3 + x*0
        return mx.stack([score, x*0])


def decisions(extra):
    # Isolate the fitter from the independent verified-planning tests.
    selected = [[3],[8,3]]
    if extra:
        selected.append([2])
    guards = [dict(x=tokens, repair=False, guard="profile", target=0) for tokens in selected]
    return [dict(x=[1],repair=True,target=0), *guards]


class ContextFit(unittest.TestCase):
    def fit_trial(self, extra, columns):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        path = Path(root.name)
        model = ContextGraph()
        try:
            fit(model,decisions(extra),{"matrix":columns},path,restore_confidence=True)
        except NoImprovement:
            self.assertFalse((path/"edits").exists())
            raise
        report = json.loads((path/"fit.json").read_text())
        self.assertTrue(report["history"][report["best_step"]]["eligible"])
        edit = np.fromfile(path/"edits/matrix.bin",dtype=np.float32)
        changes = {"matrix":mx.array(edit[None])}
        return [mx.argmax(model.logits(changes,p)).item()
                for p in ([1],[2],[8,2],[3],[8,3])]

    def test_context_only_success_needs_compensating_coordinate(self):
        before = ContextGraph()
        self.assertEqual([mx.argmax(before.logits({},p)).item()
                          for p in ([1],[2],[8,2],[3],[8,3])], [1,0,1,0,0])
        self.assertEqual(self.fit_trial(False,[0,1]),[0,1,1,0,0])
        self.assertEqual(self.fit_trial(True,[0,1]),[0,0,1,0,0])
        with self.assertRaises(NoImprovement):
            self.fit_trial(True,[0])


class PrecisionGraph:
    w = {"matrix":mx.zeros((1,2))}
    margin = Decoder.margin

    def logits(self, changes, tokens):
        x,y = changes.get("matrix",self.w["matrix"])[0]
        score = x-0.1 if tokens == [1] else y-0.2
        return mx.stack([score,0*x])


class PrecisionFit(unittest.TestCase):
    def run_trial(self, gaps, columns=(0,1)):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        net = PrecisionGraph()
        rows = [dict(x=[1], target=0, repair=True),
                dict(x=[2], target=0, repair=False, winner=1,guard="profile")]
        try:
            fit(net,rows,{"matrix":list(columns)},root,native_gaps=gaps)
        except NoImprovement:
            self.assertFalse((root/"edits").exists())
            raise
        report = json.loads((root/"fit.json").read_text())
        edit = np.fromfile(root/"edits/matrix.bin",dtype=np.float32)
        return report, [net.logits({"matrix":mx.array(edit[None])},r["x"])[0].item() for r in rows]

    def test_only_solver_target_changes(self):
        with self.assertRaises(NoImprovement):
            self.run_trial(None)
        report, scores = self.run_trial({1:0.04})
        before = report["history"][0]
        self.assertFalse(before["eligible"])
        self.assertEqual(before["protection"]["profile"]["lost"],1)
        self.assertAlmostEqual(before["native_alignment"]["extra_log_odds"],0.24)
        self.assertTrue(report["history"][report["best_step"]]["eligible"])
        self.assertGreater(scores[0],0)
        self.assertAlmostEqual(scores[1],0.04,places=5)
        with self.assertRaises(NoImprovement):
            self.run_trial({1:0.04},columns=(0,))

    def test_bad_or_unbound_lead_fails(self):
        for gaps in ({}, {0:0.1}, {1:-0.1}, {1:True}, {1:np.nan}):
            with self.assertRaises(ValueError):
                self.run_trial(gaps)


class MovingRival:
    """A repair boosts a distractor, while a weaker alternative can move separately."""
    w = {"matrix": mx.zeros((1,3))}
    margin = Decoder.margin

    def logits(self, changes, tokens):
        x,y,z = changes.get("matrix", self.w["matrix"])[0]
        if tokens == [1]:
            return mx.stack([x-0.1, 0*x, 0*x-1])
        return mx.stack([y-0.2, 0.2*x, z-0.05])


class MovingRivalFit(unittest.TestCase):
    def test_rising_log_odds_can_leave_a_losing_target(self):
        net = MovingRival()
        rows = [dict(x=[1], target=0, repair=True),
                dict(x=[2], target=0, repair=False, winner=1, guard="profile")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit(net,rows,{"matrix":[0,1,2]},root,native_gaps={1:0.04})
            report = json.loads((root/"fit.json").read_text())
            edit = np.fromfile(root/"edits/matrix.bin",dtype=np.float32)
        weights = {"matrix":mx.array(edit[None])}
        for row in rows:
            self.assertEqual(mx.argmax(net.logits(weights,row["x"])).item(),0)
        step = report["history"][report["best_step"]]
        self.assertTrue(step["eligible"])
        self.assertGreaterEqual(step["margins"][1], report["history"][0]["margins"][1])
        self.assertGreater(step["native_min_margin"],0)


class JointPreview(unittest.TestCase):
    def test_matches_export_with_strict_protection_and_returns_only_measurements(self):
        net = MovingRival()
        rows = [dict(x=[1], target=0, repair=True),
                dict(x=[2], target=0, repair=False, winner=1, guard="profile")]
        mask = {"matrix": [0,1,2]}
        opts = dict(native_gaps={1:0.04}, restore_confidence=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "cannot export"):
                fit(net, rows, mask, folder, complete_preview=True, **opts)
            report = fit(net, rows, mask, None, complete_preview=True, **opts)
            self.assertEqual(list(folder.iterdir()), [])
            self.assertEqual(set(report), {"history","repaired","repairs","best_step","feasible"})
            self.assertTrue(report["feasible"])
            self.assertEqual(report["repaired"],report["repairs"])
            json.dumps(report, allow_nan=False)
            fit(net, rows, mask, folder, **opts)
            actual = json.loads((folder/"fit.json").read_text())
            self.assertEqual(report["history"], actual["history"])
            self.assertEqual(report["best_step"], actual["best_step"])
        np.testing.assert_array_equal(np.asarray(net.w["matrix"]),np.zeros((1,3)))

    def test_repair_alone_or_protection_alone_is_insufficient(self):
        net = PrecisionGraph()
        rows = [dict(x=[1], target=0, repair=True),
                dict(x=[2], target=0, repair=False, winner=1, guard="profile")]
        for columns in ([0],[1]):
            result = fit(net, rows, {"matrix": columns}, None,
                         native_gaps={1:0.04}, complete_preview=True)
            self.assertFalse(result["feasible"])
            self.assertFalse(any(h["eligible"] and h["margins"][0]>0 for h in result["history"]))

    def test_native_preview_entry_point_never_writes_edits(self):
        from unittest.mock import patch
        from slie_cpp.internal_debug import build_candidate
        net = MovingRival()
        net.w = dict(net.w, **{"token_embd.weight": mx.zeros((3,2))})
        rows = [dict(x=[1], target=0, repair=True),
                dict(x=[2], target=0, repair=False, winner=1, guard="profile")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root/"parent"
            model.write_bytes(b"fixture")
            for options in ({}, dict(align_native=True, audit_conversion=True)):
                with self.assertRaisesRegex(ValueError,"native preview"):
                    build_candidate(model, rows, root/"invalid", root, preview_native=True, **options)
            with (patch("slie_cpp.internal_debug.load_decoder",return_value=(net,{"context_length":"8"})),
                  patch("slie_cpp.internal_debug.rank",return_value=({"matrix":np.arange(3)},{})),
                  patch("slie_cpp.guard_audit.native_guard_gaps",return_value={1:0.04}),
                  patch("slie_cpp.projection_preview.evaluate",
                        return_value=dict(protected=True,feasible=True)) as native,
                  patch("slie_cpp.internal_debug.subprocess.check_output") as bridge):
                output = build_candidate(model, rows, root/"preview",root,
                                         align_native=True,preview_native=True)
                bridge.assert_not_called()
                native.assert_called_once()
            self.assertTrue(json.loads(output.read_text())["feasible"])
            self.assertEqual({p.name for p in output.parent.iterdir()},
                             {"selection.json","training.json","preview.json"})

    def test_cpu_fit_scope_includes_every_proposal_and_restores_device(self):
        from unittest.mock import patch
        from slie_cpp.internal_debug import build_candidate
        devices = []
        class Probe(MovingRival):
            def logits(self, *args, **kwargs):
                devices.append(mx.default_device().type)
                return super().logits(*args, **kwargs)
        net = Probe()
        net.w = dict(net.w, **{"token_embd.weight": mx.zeros((3,2))})
        rows = [dict(x=[1],target=0,repair=True),
                dict(x=[2],target=0,repair=False,winner=1,guard="profile")]
        prior = mx.default_device().type
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root/"fixture"
            model.write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError,"CPU fitting"):
                build_candidate(model,rows,root/"invalid",root,cpu_fit=1)
            with (patch("slie_cpp.internal_debug.load_decoder",return_value=(net,{"context_length":"8"})),
                  patch("slie_cpp.internal_debug.rank",return_value=({"matrix":np.arange(3)},{})),
                  patch("slie_cpp.guard_audit.native_guard_gaps",return_value={1:.04}),
                  patch("slie_cpp.projection_preview.evaluate",
                        return_value=dict(protected=True,feasible=False)) as native):
                output = build_candidate(model, rows, root/"preview",root,
                                         cpu_fit=True, align_native=True,preview_native=True)
            self.assertGreater(len(devices),len(rows))
            self.assertEqual(set(devices),{mx.cpu})
            self.assertEqual(mx.default_device().type, prior)
            self.assertTrue(json.loads((output.parent/"training.json").read_text())["cpu_fit"])
            native.assert_called()
            self.assertFalse(json.loads(output.read_text())["feasible"])
            self.assertFalse((output.parent/"edits").exists())

    def test_native_veto_precedes_any_write_of_edits(self):
        from unittest.mock import patch
        net = MovingRival()
        rows = [dict(x=[1], target=0, repair=True),
                dict(x=[2], target=0, repair=False, winner=1, guard="profile")]
        opts = dict(native_gaps={1:0.04}, native_source=("model","build"))
        with tempfile.TemporaryDirectory() as tmp, patch(
                "slie_cpp.projection_preview.evaluate",
                return_value=dict(protected=False,feasible=False)):
            folder = Path(tmp)
            report = fit(net,rows,{"matrix":[0,1,2]},None,complete_preview=True,**opts)
            self.assertFalse(report["feasible"])
            self.assertEqual(report["repaired"],1)
            with self.assertRaisesRegex(NoImprovement,"native protection"):
                fit(net,rows,{"matrix":[0,1,2]},folder,**opts)
            self.assertEqual([p.name for p in folder.iterdir()],["fit_rejected.json"])
            self.assertEqual(report["history"],json.loads((folder/"fit_rejected.json").read_text())["history"])


    def test_no_export_without_attributed_repairs(self):
        from unittest.mock import patch
        rows = [dict(x=[1], target=0, repair=True),
                dict(x=[2], target=0, repair=False, winner=1, guard="profile")]
        with tempfile.TemporaryDirectory() as tmp, patch(
                "slie_cpp.projection_preview.evaluate",
                return_value=dict(protected=True,feasible=False)):
            folder = Path(tmp)
            with self.assertRaisesRegex(NoImprovement,"verified native repairs"):
                fit(MovingRival(),rows,{"matrix":[0,1,2]},folder,
                    native_gaps={1:0.04},native_source=("model","build"))
            self.assertEqual([p.name for p in folder.iterdir()],["fit_rejected.json"])


class ResponseSelection(unittest.TestCase):
    def test_incomplete_native_response_does_not_stop_search(self):
        from unittest.mock import patch

        class Curved(PrecisionGraph):
            def logits(self, changes, tokens):
                x,y = changes.get("matrix", self.w["matrix"])[0]
                score = x-0.1-0.1*x*x if tokens==[1] else 0.2+y
                return mx.stack([score,0*x])

        rows = [dict(x=[1],target=0,repair=True,response_length=2),
                dict(x=[1,0],target=0,repair=False,guard="profile",winner=0)]
        opts = dict(native_gaps={},native_source=("model","build"))
        for allowed in (True, False):
            def evaluate(model, rows, build, masks, delta):
                return dict(feasible=bool(allowed and delta[0]>1.7),protected=True)
            with patch("slie_cpp.projection_preview.evaluate",side_effect=evaluate):
                result = fit(Curved(),rows,{"matrix":[0,1]},None,complete_preview=True,**opts)
            self.assertFalse(result["history"][1]["selectable"])
            self.assertTrue(result["history"][1]["eligible"])
            self.assertEqual(result["feasible"],allowed)
            self.assertEqual(result["best_step"],2 if allowed else 0)


class WindowSelection(unittest.TestCase):
    def test_window_veto_and_later_success(self):
        from unittest.mock import patch
        from time import time
        from slie_cpp.window_preview import validate

        class Curved(PrecisionGraph):
            def logits(self, changes, tokens):
                x,y = changes.get("matrix", self.w["matrix"])[0]
                score = x-0.1-0.1*x*x if tokens==[1] else 0.2+y
                return mx.stack([score,0*x])

        rows = [dict(x=[1],target=0,repair=True,response_length=2),
                dict(x=[1,0],target=0,repair=False,guard="profile",winner=0)]
        windows = dict(plan="a"*64, expires=time()+120,groups={
            "plain":[dict(x=[2],y=[1],selected=None)],
            "header":[dict(x=[3],y=[1],selected=None)]})
        binding = validate(windows)
        opts = dict(native_gaps={},native_source=("model","build"),planning_windows=windows)
        for allowed in (False,True):
            def window(model,build,data,payload):
                return dict(binding=binding,passed=payload is None or (allowed and payload>1.7))
            with (patch("slie_cpp.projection_preview.evaluate",return_value=dict(feasible=True,protected=True)),
                  patch("slie_cpp.projection_preview.encode",side_effect=lambda masks,d:float(d[0])),
                  patch("slie_cpp.window_preview.evaluate",side_effect=window)):
                result = fit(Curved(),rows,{"matrix":[0,1]},None,complete_preview=True,**opts)
            self.assertFalse(result["history"][1]["selectable"])
            self.assertTrue(result["history"][1]["native_preflight"]["feasible"])
            self.assertFalse(result["history"][1]["planning_window"]["passed"])
            self.assertEqual(result["feasible"],allowed)
            self.assertEqual(result["best_step"],2 if allowed else 0)
