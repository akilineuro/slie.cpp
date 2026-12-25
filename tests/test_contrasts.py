"""Binary assessment design and full-answer evidence."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from slie_cpp.calibration import Calibration
from slie_cpp.evaluation.checkpoint import Assessment, Completion, eligible
from slie_cpp.evaluation.contrasts import inspect
from slie_cpp.evaluation.engine import sha


def rows(a, b):
    return [(a + " left", b"yes"), (a + " right", b"no"),
            (b + " left", b"no"), (b + " right", b"yes")]


class Design(unittest.TestCase):
    def test_perfect_cue_despite_complete_pairing(self):
        def biased(a, b):
            return [(p, b"yes" if "left" in p else b"no") for p, _ in rows(a, b)]
        result = inspect(biased("one","two"), biased("three","four"))
        self.assertEqual(len(result.pairs), 2)
        self.assertEqual(result.blockers, ("perfect_single_cue",))
        self.assertNotIn("left", str(result.summary()))

    def test_rule_orientation_cannot_be_fitted_on_test(self):
        train = [(p, b"yes" if "left" in p else b"no") for p, _ in rows("one","two")]
        test = [(p, b"no" if "left" in p else b"yes") for p, _ in rows("three","four")]
        self.assertFalse(inspect(train, test).cues)

    def test_duplicate_and_missing_opposites(self):
        train = rows("one", "two")
        self.assertIn("repeated_prompt", inspect(train, train).blockers)
        self.assertIn("incomplete_counterexamples", inspect(train, rows("a","b")[:-1]).blockers)

    def test_disjoint_matching_reassigns_first_choice(self):
        test = [("a x", 0), ("b x", 1), ("b y", 0), ("a z", 1)]
        train = [(p, int(y == b"no")) for p,y in rows("first","second")]
        self.assertEqual(inspect(train, test).pairs, ((0,3),(2,1)))

    def test_mixed_open_answers_unchanged(self):
        self.assertIsNone(inspect(rows("one","two"), [("other", b"new")]))
        self.assertIsNone(inspect(rows("one","two")[:2], rows("three","four")))

    def test_only_one_side_correct_is_not_paired_transfer(self):
        contrast = inspect(rows("one","two"), rows("three","four"))
        self.assertFalse(contrast.blockers)
        comparisons = {role: {mode: dict(held_out=[[False, False] for _ in range(4)])
                              for mode in ("plain","catalog")} for role in ("parent","original")}
        for sides in comparisons.values():
            for groups in sides.values():
                for i, j in contrast.pairs:
                    groups["held_out"][i][1] = True
        self.assertFalse(contrast.evidence(comparisons)[1])
        for sides in comparisons.values():
            for groups in sides.values():
                groups["held_out"][contrast.pairs[0][1]][1] = True
        self.assertTrue(contrast.evidence(comparisons)[1])

    def test_assessment_requires_matched_gain_in_both_contexts(self):
        with tempfile.TemporaryDirectory() as root:
            base, edit = Path(root)/"base", Path(root)/"edit"
            base.write_bytes(b"base")
            edit.write_bytes(b"edit")
            cases = rows("one","two") + [("retain", b"yes")] + rows("three","four")
            header = (7,)*64
            ids = tuple((i,) for i in range(len(cases)))
            encoded = (header,*ids,*(header + x for x in ids))
            targets = tuple((group, answer[0], answer)
                            for group, (_, answer) in zip(["repair"]*4+["retention"]+["held_out"]*4,
                                                         cases, strict=True))
            panel = Assessment(Calibration(base,tuple(x for x,_ in cases),"header"),targets,
                               encoded,sha(base),Completion(tuple(y for _,y in cases),3,"line"))
            def capture(path, *_):
                result = {}
                for mode in ("plain","cached"):
                    values = []
                    for i, (_, answer) in enumerate(cases):
                        ok = i == 4 or (path == edit and (mode == "plain" or answer == b"yes"))
                        text = answer if ok else b"?"
                        values.append(((text[0],), (text,), "stop", text, True))
                    result[mode] = values
                return result
            with patch.object(Calibration,"encode",return_value=encoded), patch(
                    "slie_cpp.evaluation.checkpoint.capture",side_effect=capture):
                result = panel.measure(Path(root), (base, sha(base)), (edit, sha(edit)))
            self.assertTrue(eligible(result["comparisons"]["parent"]))
            self.assertFalse(result["passed"])
            panel.check_domain_evidence(result)
            for field in ("passed","contrast"):
                changed = deepcopy(result)
                changed[field] = True
                with self.assertRaises(PermissionError):
                    panel.check_domain_evidence(changed)
