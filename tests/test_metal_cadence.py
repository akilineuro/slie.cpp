from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from metal_cadence import COUNT, ORDER, SLOTS, audit


class CadenceAudit(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(spacing=s,budget=b,rss=1024**3,
                 stats=dict(hits=COUNT*32,capacity=SLOTS,resident=64,reserved=64,peak_active=COUNT,
                            active=0,queued=0,pending_prefill=0,cancelled_decode=0,cancelled_prefill=0,
                            cancelled_queued=0),
                 records=[dict(index=i,launch=1,visible=[500000000,600000000],end=1500000000,
                               tokens=2,digest="ac"*32) for i in range(COUNT)])
            for s,b in ORDER]

    def test_deadlines_and_worst_gap(self):
        records = self.rows[0]["records"]
        records[0]["visible"][0] += 1
        records[1]["end"] += 1
        report = list(audit(self.rows))
        self.assertEqual(report[0][5],100)
        self.assertEqual(report[0][7:9],[47,47])
        self.assertEqual(report[1][7:9],[48,48])

    def test_bad_stream(self):
        r = self.rows[-1]["records"][0]
        for k,v in (("digest","ba"*32),("index",2),("launch",500000001),("tokens",1),
                    ("visible",[]),("visible",[500,400]),("end",1)):
            with self.subTest(k=k):
                prior = r[k]
                r[k] = v
                with self.assertRaises(ValueError):
                    list(audit(self.rows))
                r[k] = prior

    def test_missing_run_and_leaked_cache(self):
        with self.assertRaises(ValueError):
            list(audit(self.rows[:-1]))
        for k in ("hits","capacity","resident","reserved","queued","pending_prefill","cancelled_decode"):
            with self.subTest(k=k):
                stats = self.rows[1]["stats"]
                stats[k] += 1
                with self.assertRaises(ValueError):
                    list(audit(self.rows))
                stats[k] -= 1
