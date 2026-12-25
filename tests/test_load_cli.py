"""Reject unsafe benchmark dimensions before opening a model or starting HTTP."""
import subprocess
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LoadCliTests(unittest.TestCase):
    def invoke(self, script, *args):
        return subprocess.run([sys.executable, ROOT/"experiments"/script, *args],
                              capture_output=True, text=True, timeout=10)

    def test_scenario_is_explicit(self):
        missing = self.invoke("scale_demand.py")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("--users", missing.stderr)
        result = self.invoke("scale_demand.py", "--users", "731", "9323", "--active-fraction", "1")
        self.assertEqual(result.returncode, 0)
        self.assertEqual([line.split(",")[0] for line in result.stdout.splitlines()[1:]], ["731","9323"])

    def test_http_bounds(self):
        for args, reason in [
            (["--clients","101","--active","50","--queue","50"],"fit active + queue"),
            (["--backend","metal","--active",str(2**31)],"invalid engine"),
            (["--backend","metal","--active","65","--clients","66","--queue","0"],"fit active + queue"),
            (["--backend","cpu","--active",str(2**31)],"invalid engine"),
            (["--backend","cpu","--active","65","--clients","66","--queue","0"],"fit active + queue"),
            (["--queue","-1"],"invalid engine"),
            (["--first-ms","nan"],"finite positive"),
            (["--complete-ms","inf"],"finite positive"),
            (["--first-ms","250","--complete-ms","100"],"first <= completion"),
        ]:
            with self.subTest(args=args):
                result = self.invoke("http_load.py", *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn(reason, result.stderr)
