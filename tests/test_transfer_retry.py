from copy import deepcopy
from pathlib import Path
import sys
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"python"),str(root/"experiments")]
from audit_transfer_retry import grid,verify_rows


class RetryAudit(unittest.TestCase):
    def test_grid(self):
        for op,text in enumerate((b" (x+y)*3\n",b" (x-y)*3\n",b" y+x*3\n",b" x-y*3\n")):
            self.assertEqual(grid((op,3,"x","y"),text),"pass")
            self.assertEqual(grid((op^2,3,"x","y"),text),"fail")
            self.assertEqual(grid((op,3,"x","y"),b" call(x)\n"),"unknown")

    def setUp(self):
        self.order = ["reword","101"]
        self.status = {"parent":["fail","unknown"],"reword":["fail","pass"],"101":["pass","pass"]}
        self.traces = {name:[[[i,"200a",None,2048,2051]] for _ in range(2)]
                       for i,name in enumerate(self.status)}
        self.attempts = [[[i],"200a",2051,2048] for i in range(3)]
        stats = dict(active=0,queued=0,resident=2048,reserved=2048,processed=0)
        self.data = dict(before=stats,after=dict(stats,processed=12),
                         rows=[[0,self.attempts,True,"200a"],[1,self.attempts[:1],False,"200a"]])

    def audit(self,data):
        return verify_rows(data,self.order,self.traces,self.status)

    def test_accept(self):
        self.assertEqual(self.audit(self.data),dict(correct=[0],pairs=[],unknown=1,extra=2,second=1,processed=12))

    def test_bad_trace(self):
        for mutate in (lambda d:d["after"].update(processed=11),lambda d:d["after"].update(active=1),
                       lambda d:d["rows"][0].__setitem__(2,False),lambda d:d["rows"][0].__setitem__(3,"00"),
                       lambda d:d["rows"][0][1].pop(),lambda d:d["rows"][1][1].append(self.attempts[1]),
                       lambda d:d["rows"][0][1][2][0].append(3),lambda d:d["rows"].reverse()):
            data = deepcopy(self.data)
            mutate(data)
            with self.assertRaises(ValueError):
                self.audit(data)

    def test_stop_after_unknown(self):
        self.status["reword"][0] = "unknown"
        with self.assertRaises(ValueError):
            self.audit(self.data)
