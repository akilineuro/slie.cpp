import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from slie_cpp.calibration import Calibration
from slie_cpp.checkpoint_worker import check_manifest
from slie_cpp.evaluation.checkpoint import Assessment, Completion, eligible
from slie_cpp.evaluation.instructions import InstructionPair


class InstructionTests(unittest.TestCase):
    def setUp(self):
        prefix = (7,)*64
        rows = tuple((i,) for i in range(5))
        self.panel = Assessment(
            Calibration(Path("synthetic"), ("train", "copy XY", "copy ZQ", "swap ZQ", "swap XY"), "header"),
            (("repair", 1, b"a"), ("retention", 2, b"X"), ("retention", 3, b"Z"),
             ("held_out", 4, b"Q"), ("held_out", 5, b"Y")),
            (prefix, *rows, *(prefix+x for x in rows)), "a"*64,
            Completion((b"abc", b"XY", b"ZQ", b"QZ", b"YX"), 4),
            instruction_pairs=(InstructionPair(0, 1, "XY"), InstructionPair(1, 0, "ZQ")),
        )

    def test_binding(self):
        a = self.panel
        raw = a.manifest
        self.assertNotIn(b"XY", raw)
        self.assertNotIn("XY", repr(a.instruction_pairs))
        self.assertEqual(json.loads(raw)["instruction_pairs"], [[0,1], [1,0]])
        self.assertNotEqual(raw, replace(a, instruction_pairs=None).manifest)
        check_manifest(raw, [{"repair":True, "x":[0]}])
        with self.assertRaises(PermissionError):
            check_manifest(raw, [{"repair":True, "x":[0]}, {"repair":False, "x":[4]}])
        for pairs in ((), [a.instruction_pairs[0]], (InstructionPair(0,0,"XY"),),
                      (InstructionPair(True,0,"ZQ"),), (InstructionPair(-1,0,"ZQ"),),
                      (InstructionPair(0,1,""),), (InstructionPair(0,1,"missing"),),
                      a.instruction_pairs*2):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                replace(a, instruction_pairs=pairs)
        for prompt in ("copy XY XY", "copy XYZ", "copy AXY", "password=XY"):
            with self.assertRaises(ValueError):
                replace(a, bank=replace(a.bank, prompts=("train",prompt,*a.bank.prompts[2:])))
        with self.assertRaises(ValueError):
            replace(a, bank=replace(a.bank, prompts=("train XY",*a.bank.prompts[1:])))
        with self.assertRaises(ValueError):
            replace(a, completion=None)
        with self.assertRaises(ValueError):
            replace(a, targets=(*a.targets[:-1], ("held_out",2,b"X")),
                    completion=Completion((*a.completion.answers[:-1], b"XY"),4))

    def test_exclusion_before_tokenization(self):
        groups = {"repair": [("other",1,b"a")], "retention": [("password=XY",2,b"X")],
                  "held_out": [("swap XY",5,b"Y")]}
        with patch.object(Calibration, "encode") as encode, self.assertRaises(ValueError):
            Assessment.freeze(Path("missing"), Path("."), "header", groups,
                              completion=Completion((b"abc", b"XY", b"YX"),3),
                              instruction_pairs=(InstructionPair(0,0,"XY"),))
        encode.assert_not_called()

    def test_unrelated_gain_cannot_cover_failed_pair(self):
        a = self.panel
        models = dict(original="a",parent="b",candidate="c")
        def rows(before):
            return {mode:dict(repair=[not before], retention=[True, True],
                              held_out=[not before]*2) for mode in ("plain","catalog")}
        complete = {k:rows(k!="c") for k in "abc"}
        first = {k:rows(k!="c") for k in "abc"}
        def capture(*args, failures, **kwargs):
            failures["c"] = {
                mode: {group: [None if ok else "different_bytes" for ok in outcomes]
                       for group, outcomes in groups.items()}
                for mode, groups in complete["c"].items()
            }
            return models, complete, first
        with patch.object(Assessment, "_capture", side_effect=capture):
            self.assertTrue(a.measure(None,None,(None,"c"))["passed"])
            complete["c"]["catalog"]["held_out"][1] = False
            result = a.measure(None,None,(None,"c"))
            self.assertTrue(all(eligible(v) for v in result["comparisons"].values()))
            self.assertFalse(result["passed"])
            stats = result["instruction_pairs"]["parent"]["catalog"]
            self.assertEqual(stats["both_correct"], 1)
            a.check_domain_evidence(result)
            with self.assertRaises(PermissionError):
                a.check_domain_evidence(dict(result, passed=True))
            stats["both_correct"] = 2
            with self.assertRaises(PermissionError):
                a.check_domain_evidence(result)

    def test_already_correct_challenge_blocks_fit(self):
        a = self.panel
        models = dict(original="a"*64,parent="b"*64)
        scores = {d:{m:dict(repair=[False], retention=[True,True], held_out=[False,False])
                     for m in ("plain","catalog")} for d in models.values()}
        scores["b"*64]["catalog"]["held_out"][0] = True
        with patch.object(Assessment, "_capture", return_value=(models,scores,scores)), \
                patch("slie_cpp.evaluation.checkpoint.sha", side_effect=list(models.values())):
            result = a.readiness(None,(None,models["parent"]))
        self.assertFalse(result["passed"])
        self.assertEqual(result["blockers"], [["complete","parent","catalog","instruction_pairs","challenge_incorrect"]])
        with self.assertRaises(PermissionError):
            a.check_coverage(dict(result, passed=True))
