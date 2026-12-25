from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_mixed_prefill import compare, pause, summary
from experiments.mixed_prefill import specification, options


class MixedPrefill(unittest.TestCase):
    targets=dict(first_ms=500,complete_ms=1000,gap_ms=100)
    row=dict(id=0,status=200,count=3,prompt_tokens=329,cached=64,
             lag=.001,first=.25,visible=[.25,.30,.35],elapsed=.4)

    def test_distinct_deadlines(self):
        stalled=dict(self.row,visible=[.25,.26,.39])
        late=dict(self.row,elapsed=1.1)
        refused=dict(status=429,elapsed=.01,lag=.001)
        result=summary([self.row,stalled,late,refused],self.targets,1)
        self.assertEqual(result["timely_pct"],25)
        self.assertEqual(result["two_deadlines"],2)
        self.assertEqual(result["stalled"],1)
        self.assertEqual(result["max_gap_p95_ms"],130)
        self.assertEqual(result["uncached"],795)
        self.assertEqual(result["generated"],9)
        self.assertIsNone(summary([refused],self.targets,1)["max_gap_p95_ms"])

    def test_gaps_require_complete_ordered_stream(self):
        for times in ([.25,.3],[.25,.39,.35],[.25,.3,.5],[]):
            with self.assertRaises(ValueError):
                pause(dict(self.row,visible=times))

    def test_adaptive_options(self):
        self.assertEqual(options("adaptive"),dict(decode_prefill_budget=0,metal_adaptive_prefill=True))
        self.assertEqual(options(64),dict(decode_prefill_budget=64,metal_adaptive_prefill=False))
        self.assertEqual(options(0),dict(decode_prefill_budget=0,metal_adaptive_prefill=False))
        with self.assertRaisesRegex(ValueError,"adaptive,64"):
            compare(None,None,[],adaptive=True)

    def test_invalid_run(self):
        with self.assertRaisesRegex(ValueError,"duplicate"):
            compare(None,None,[Path("."),Path(".")])
        for value in (False,32,128):
            with self.assertRaises(ValueError):
                specification(None,None,value)
