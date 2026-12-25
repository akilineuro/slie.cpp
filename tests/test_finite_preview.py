from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from slie_cpp.finite_preview import assess, preview_step
from slie_cpp.guard_audit import scores


def line(gap, *, stop=True, nll=0.1):
    return [
        (4, 4 if gap > 0 else 6, nll, gap),
        (7, 7 if stop else 8, nll, 1 if stop else -1),
    ]


class Finite(TestCase):
    def test_full_line_and_conversion(self):
        prior = [line(-2), line(1)]
        for new in (line(1, stop=False), line(-1)):
            self.assertFalse(assess(prior, prior, [new, prior[1]], 1)["supported"])
        good = [line(1), prior[1]]
        self.assertTrue(assess(prior, prior, good, 1)["supported"])
        self.assertFalse(assess(prior, good, good, 1)["supported"])

    def test_replay_and_confidence_veto(self):
        prior = [line(-1), line(1)]
        for bad in (line(1, stop=False), line(1, nll=0.13)):
            self.assertFalse(assess(prior, prior, [line(1), bad], 1)["supported"])

    @patch("slie_cpp.finite_preview.scores")
    def test_batched_header_loss_rejects(self, score):
        old = [line(-1), line(1)] * 2
        new = [line(1), line(1)] * 2
        score.side_effect = [old, old, new, old, old, new[:3] + [line(-1)]]
        panels = [([([i], [4, 7])], [([i + 1], [4, 7])]) for i in (1, 3)]
        result = preview_step(None, None, "blk.0.attn_k.weight", [0.1], panels)
        self.assertIsNone(result["projection"])
        self.assertEqual(
            [r["supported"] for r in result["reports"]], [True, True, True, False]
        )

    @patch("slie_cpp.guard_audit.subprocess.check_output")
    def test_margin_parser(self, run):
        for predicted, gap in [
            (3, 1),
            (4, -1),
            (4, 0),
            (3, 0),
            (4, 1),
            (3, -1),
            (3, float("nan")),
        ]:
            run.return_value = f"header\n0 1 3 {predicted} 0.7 {gap}\n"
            if (predicted, gap) in ((3, 1), (4, -1), (4, 0), (3, 0)):
                self.assertEqual(
                    scores(None, [([1], [3])], Path("."), margins=True)[0][0][-1], gap
                )
            else:
                with self.assertRaises(ValueError):
                    scores(None, [([1], [3])], Path("."), margins=True)
