import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_pending import check_classes, breakdown, check_budget, compare, longest_refusal_run, paired


class PendingTrial(unittest.TestCase):
    def test_denominators_and_tokens(self):
        ok=dict(status=200,lag=0,first=.2,elapsed=.5,prompt_tokens=70,cached=64,count=4)
        refusal=dict(status=429,lag=0,elapsed=.003)
        rows=[dict(ok,id=0,prompt_tokens=326,first=.6,elapsed=.8),
              dict(ok,id=1),dict(refusal,id=2),dict(refusal,id=5)]
        groups=breakdown(rows,dict(first_ms=500,complete_ms=1000),1)
        self.assertEqual(groups["all"]["timely_pct"],25)
        self.assertEqual(groups["all"]["generated"],8)
        self.assertEqual(groups["short"]["timely_pct"],50)
        self.assertEqual(groups["extended"]["uncached"],262)
        self.assertEqual(groups["extended"]["timely_tokens"],0)
        self.assertEqual(groups["short"]["timely_tokens"],4)
        groups=breakdown(rows[1:],dict(first_ms=500,complete_ms=1000),1)
        self.assertEqual(groups["extended"]["timely_pct"],0)
        self.assertIsNone(groups["extended"]["complete_ms"])

    def test_budget_and_refusals(self):
        start=dict(rejected_pending=0,rejected_queue=0,rejected_other=0)
        end=dict(start,rejected_pending=2)
        samples=[dict(pending_prefill=512)]
        self.assertEqual(check_budget(samples,start,end,512),(512,2))
        self.assertEqual(check_budget(samples,start,start,0),(512,0))
        for limit in (0,511):
            with self.assertRaises(ValueError):
                check_budget(samples,start,end,limit)
        for value in (-1,False,1.5):
            with self.assertRaises(ValueError):
                check_budget([dict(pending_prefill=value)],start,end,512)
        with self.assertRaises(ValueError):
            check_budget(samples,start,dict(end,rejected_other=1),512)

    def test_reservation(self):
        start=dict(rejected_queue=0,rejected_pending=0,rejected_other=0)
        end=dict(start,rejected_queue=3)
        samples=[dict(pending_prefill=500)]
        self.assertEqual(check_budget(samples,start,end,512,256),(500,0))
        with self.assertRaises(ValueError):
            check_budget(samples,start,end,512)
        with self.assertRaises(ValueError):
            check_budget(samples,start,start,512,256)
        check_classes([("a",320,64,1),("b",255,0,1)],256)
        with self.assertRaises(ValueError):
            check_classes([("a",319,64,1)],256)

    def test_streaks(self):
        rows=[dict(status=status) for status in (429,429,200,429,429,429)]
        self.assertEqual(longest_refusal_run(rows),3)
        self.assertEqual(longest_refusal_run(rows[2:3]),0)

    def test_matched_subset(self):
        spec=dict(first_ms=500,complete_ms=1000)
        def rows(times):
            return [dict(status=429 if t is None else 200,id=i,index=i,first=.2,elapsed=t)
                    for i,t in enumerate(times)]
        a=rows([.5,1.3,.5,None,1.8])
        b=rows([1.3,1,None,.5,.9])
        self.assertEqual(paired(a,b,spec),dict(common=3,gained=2,lost=1))
        with self.assertRaises(ValueError):
            paired(a,b[::-1],spec)

    def test_duplicate_run(self):
        with self.assertRaisesRegex(ValueError,"duplicate run"):
            compare(None,None,[Path("."),Path(".")])
