import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from slie_cpp.calibration import Calibration
from slie_cpp.evaluation import assignment
from slie_cpp.evaluation.checkpoint import Assessment, Completion


class AssignmentPanel(unittest.TestCase):
    def setUp(self):
        header = (8,) * 64
        ids = ((3,), (4,), (5,), (6,))
        self.panel = Assessment(
            Calibration(Path("original"), ("A", "B", "C", "D"), "header"),
            (("repair", 1, b"x"), ("retention", 1, b"x"),
             ("held_out", 1, b"x"), ("held_out", 2, b"y")),
            (header, *ids, *(header + x for x in ids)), "f" * 64,
            Completion((b"x", b"x", b"x", b"y"), 2, "line"),
        )
        self.bound = replace(self.panel, assignment_pairs=((2, 3),))

    def test_binding(self):
        self.assertNotEqual(self.bound.manifest, self.panel.manifest)
        for bad in ((), ((2,3),(3,2)), ((0,3),), ((2,4),), ((True,3),), [(2,3)], ((2,2),)):
            with self.assertRaises(ValueError):
                replace(self.panel, assignment_pairs=bad)
        with self.assertRaises(ValueError):
            replace(self.bound, completion=replace(self.panel.completion, stop="eos"))

    def test_swapped_continuations_and_boundary(self):
        with patch("subprocess.check_output", return_value="5 1 7\n5 2 7\n6 2 7\n6 1 7\n") as proc:
            seq = assignment._requests(self.bound, Path("model"), Path("."), "plain")
            self.assertEqual([y for x,y in seq], [[1,7],[2,7],[2,7],[1,7]])
            self.assertEqual(bytes.fromhex(proc.call_args.kwargs["input"]), b"Cx\nCy\nDy\nDx\n")
            with self.assertRaises(ValueError):
                assignment._requests(self.bound, Path("model"), Path("."), "catalog")

    def test_revocation_before_score(self):
        with patch.object(assignment, "_requests"), patch("slie_cpp.guard_audit.scores") as score:
            with self.assertRaises(PermissionError):
                assignment.capture_pairs(self.bound, None, None, {}, unittest.mock.Mock(
                    side_effect=[None, PermissionError()]))
            score.assert_not_called()

    def test_generated_behavior_separate_from_score_and_gate(self):
        def raw(values):
            rows = [((t,), (v,), None, v, True) for t,v in values]
            return {"plain": rows, "cached": rows}

        old = raw([(1,b"x"),(1,b"x"),(1,b"x"),(1,b"x")])
        new = raw([(1,b"x"),(2,b"y"),(1,b"x"),(2,b"y")])
        traces = [[(t,1,1.0)] for t in (1,2,2,1)]
        original = (Path("original"), self.panel.original)
        edit = (Path("edit"), "e" * 64)
        with (patch("slie_cpp.evaluation.checkpoint.sha", side_effect=lambda p: dict([original,edit])[p]),
              patch.object(Calibration, "encode", return_value=self.panel.encoded),
              patch("slie_cpp.evaluation.checkpoint.capture", side_effect=[old,new,old,new]),
              patch.object(assignment, "_requests"),
              patch("slie_cpp.guard_audit.scores", return_value=traces) as score):
            reference = self.panel.measure(None, original, edit)
            result = self.bound.measure(None, original, edit)
            self.assertEqual(score.call_count, 4)
        self.assertFalse(result["passed"])
        self.assertEqual(result["comparisons"], reference["comparisons"])
        for mode in ("plain","catalog"):
            item, = result["assignments"]["parent"][mode]
            self.assertEqual(item["repeated_line"], [True,False])
            self.assertEqual(item["generated_both_correct"], [False,True])
            self.assertFalse(item["complete"]["both_exact"])
