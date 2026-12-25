from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import audit_stride_load as audit
finally:
    sys.path.remove(str(ROOT/"experiments"))


class Load(unittest.TestCase):
    def test_schedule(self):
        expected = {i:i for i in range(96)}
        rows = []
        for i in range(audit.N):
            start = 10+(i//audit.BURST)*audit.PERIOD
            rows.append(dict(index=i,arrival=[start,1],submitted=start+1_000_000,
                             end=start+3_000_000,record=(i*37)%96))
        data = dict(origin=10,rows=rows)
        self.assertEqual(audit.timings(data,expected)["latency_p95"],3)
        for bad in (dict(index=1),dict(arrival=[9,1]),dict(record=1),dict(end=2)):
            with self.assertRaises(ValueError):
                audit.timings(dict(data,rows=[{**rows[0],**bad},*rows[1:]]),expected)

    def test_memory(self):
        good = [20,16,0,128,256,1500]
        data = dict(origin=10,initial=1000,samples=[good])
        self.assertEqual(audit.samples(data),(128,1500))
        for i,val in enumerate([9,17,1,257,2049,999]):
            bad = good.copy()
            bad[i] = val
            with self.assertRaises(ValueError):
                audit.samples(dict(data,samples=[bad]))

    def test_percentile(self):
        self.assertEqual(audit.p95(range(100,0,-1)),95)
