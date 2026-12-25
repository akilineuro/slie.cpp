from copy import deepcopy
from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import audit_page_load as audit
finally:
    sys.path.remove(str(ROOT/"experiments"))


class PageLoad(TestCase):
    def test_order_balance(self):
        orders = list(audit.orders())
        self.assertEqual(len(set(orders)),6)
        for column in zip(*orders):
            self.assertCountEqual(column,2*audit.MODES)

    def test_trace(self):
        pieces = {1:(False,b"a"),2:(True,b"")}
        row = [[1,"61",None,1024,1025,20],[2,"","stop",1024,1025,30]]
        self.assertEqual(audit.trace(row,pieces),[[1,"61",None],[2,"","stop"]])
        for i,bad in ((1,"62"),(2,"stop"),(5,float("inf"))):
            changed = deepcopy(row)
            changed[0][i] = bad
            with self.assertRaises(ValueError):
                audit.trace(changed,pieces)

    def test_metrics(self):
        first = [[1,"61",None,1024,1537,10]]
        other = [[1,"61",None,1024,1050,12],[2,"","stop",1024,1050,50]]
        retry = [[1,"61",None,1536,1537,40],[2,"","stop",1536,1537,60]]
        data = dict(mode="page",size=513,start=20,counts=[0,1,1],first=first,
                    rows=[retry,other,deepcopy(other)],work=4)
        self.assertEqual(audit.metrics(data,[1050,1050]),[20/1e6,40/1e6,38/1e6,4])
        for key,bad in (("mode","direct"),("size",514),("start",11),("work",3),
                        ("counts",[0,0,2]),("first",[])):
            with self.assertRaises(ValueError):
                audit.metrics(dict(data,**{key:bad}),[1050,1050])
        for i,bad in ((2,"length"),(3,1024),(4,1538),(5,60)):
            changed = deepcopy(data)
            changed["rows"][0][0][i] = bad
            with self.assertRaises(ValueError):
                audit.metrics(changed,[1050,1050])
