from copy import deepcopy
from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import audit_long_retry as audit
finally:
    sys.path.remove(str(ROOT/"experiments"))


class LongRetry(TestCase):
    def test_shared_history(self):
        a = [[11,[0.,1.]],[12,[2.,3.]],[13,[4.,5.]]]
        b = [[11,[1.,2.]],[14,[4.,5.]],[13,[104.,105.]]]
        self.assertEqual(audit.drift(a,b),dict(matched_inputs=2,first_changed=2,max_abs=2.,mean_abs=1.5))
        self.assertEqual(audit.drift(a,a),dict(matched_inputs=3,first_changed=None,max_abs=0.,mean_abs=0.))

    def test_trace(self):
        pieces = {2:(False,b"x"),3:(True,b"")}
        rows = [[2,"78",None,1024,1537,[1.]*32],[3,"","stop",1024,1537,[1.]*32]]
        audit.trace(rows,pieces,513,1024)
        for i,bad in enumerate((7,"79","stop",1536,1024,[0.]*31)):
            changed = deepcopy(rows)
            changed[0][i] = bad
            with self.assertRaises(ValueError):
                audit.trace(changed,pieces,513,1024)
        rows[0][-1][-1] = float("nan")
        with self.assertRaises(ValueError):
            audit.trace(rows,pieces,513,1024)

    def test_control_window(self):
        pieces = {2:(False,b"x")}
        rows = [[2,"78",None,1024,9217,[0.]*32] for _ in range(32)]
        rows[-1][2] = "length"
        audit.trace(rows,pieces,8193,1024,limit=32)
        with self.assertRaises(ValueError):
            audit.trace(rows,pieces,8193,1024)
        rows[7][2] = "length"
        with self.assertRaises(ValueError):
            audit.trace(rows,pieces,8193,1024,limit=32)

    def test_first_line_oracle(self):
        task = ("tail",7,"arr","k")
        self.assertTrue(audit.grade(task,b" arr[len(arr)-k::7]\n"))
        self.assertFalse(audit.grade(task,b" arr[-k::7]\n"))
        self.assertFalse(audit.grade(task,b" arr[len(arr[len(arr)-len(arr"))

    def test_retry_work(self):
        def stats(active,processed,hits):
            tokens = 1024+(528 if active else 0)
            return dict(active=active,queued=0,pending_prefill=0,reserved=tokens,resident=tokens,
                        capacity=2048,processed=processed,hits=hits,bytes_per_token=24576)
        data = dict(stats=[stats(0,0,0),stats(1,514,1024),stats(0,522,1024),stats(0,1042,2048)],
                    retry=[None]*8,direct=[None]*8,direct_ns=2,reuse_ns=1)
        audit.accounting(data,513,"cpu")
        for index,field in ((0,"pending_prefill"),(1,"resident"),(2,"processed"),(3,"hits")):
            changed = deepcopy(data)
            changed["stats"][index][field] += 1
            with self.assertRaises(ValueError):
                audit.accounting(changed,513,"cpu")
