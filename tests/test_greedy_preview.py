import unittest
from pathlib import Path
from unittest.mock import patch

from slie_cpp.projection_preview import greedy_lines


class GreedyPreview(unittest.TestCase):
    def test_raw_bytes_stop_and_limit(self):
        table = {1:(False,b" "),2:(False,b"5\n\n"),3:(True,b"EOS"),4:(False,b"\xff")}
        with (patch("subprocess.check_output",return_value="1 2\n3\n4 1\n") as cli,
              patch("slie_cpp.sequence_targets.pieces",return_value=table)):
            got = greedy_lines("parent",[[8],[9],[10]],Path("build"),limit=2,preview="overlay\n")
        self.assertEqual(cli.call_args.kwargs["input"],"overlay\n8\n9\n10\n")
        self.assertIn("--preview-deltas",cli.call_args.args[0])
        self.assertEqual([(r["raw"],r["stopped"]) for r in got],
                         [(b" 5\n\n",True),(b"",True),(b"\xff ",False)])

    def test_invalid_input_before_subprocess(self):
        with patch("subprocess.check_output") as cli:
            for batch,n in (([],1),([[]],1),([[True]],1),([[1]],False),([[0]],65),
                            ([[0]]*65,64),([[0]*65536],2),([[-1]],1)):
                with self.assertRaises(ValueError):
                    greedy_lines("model",batch,Path("."),limit=n)
            cli.assert_not_called()

    def test_no_partial_response_or_tokens_after_stop(self):
        for response in ("1\n","1 1 1\n","2 1\n","1 1\n1\n"):
            with (patch("subprocess.check_output",return_value=response),
                  patch("slie_cpp.sequence_targets.pieces",return_value={1:(False,b"x"),2:(False,b"\n")}),
                  self.assertRaises(ValueError)):
                greedy_lines("model",[[0]],Path("."),limit=2)

    def test_consent_checked_before_and_after_generation(self):
        for approvals in ([False],[True,False],[True,True,False]):
            with (patch("subprocess.check_output",return_value="2\n"),
                  patch("slie_cpp.sequence_targets.pieces",return_value={2:(False,b"\n")}),
                  self.assertRaises(PermissionError)):
                greedy_lines("model",[[0]],Path("."),authorize=iter(approvals).__next__)
