from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import audit_slice_stream as a
from experiments.slice_stream import route,target,KEYS,SWITCH,RETIRE,CYCLE


class StreamTests(unittest.TestCase):
    def test_routes(self):
        for i,key in enumerate(KEYS):
            for offset,expected in ((SWITCH-1,"base"),(SWITCH,key),(RETIRE-1,key),(RETIRE,"base")):
                self.assertEqual(route(i*CYCLE+offset,"worker"),expected)
                self.assertEqual(route(i*CYCLE+offset,"baseline"),"base")

    def test_truncate(self):
        stream=[[i,"00",None] for i in range(15)]+[[15,"00","length"]]
        refs={"base":[stream]*12}
        self.assertEqual(target(refs,6,"baseline")[-1],[9,"00","length"])
        self.assertIsNone(stream[9][2])
        self.assertEqual(target(refs,0,"baseline"),stream)

    def test_boundary(self):
        rows=[dict(submit=0,times=[1,3],version="base"),
              dict(submit=1,times=[3,4],version="base")]
        stats=dict(active=1,queued=1)
        self.assertEqual(a.check_window(rows,2,"base",stats),(1,1))
        with self.assertRaises(ValueError):
            a.check_window(rows,2,"other",stats)
        rows[0]["times"]=[2.5,3]
        with self.assertRaises(ValueError):
            a.check_window(rows,2,"base",stats)

    def test_fail_closed(self):
        events=[[i,"ff",None] for i in range(15)]+[[15,"ff","length"]]
        row=dict(request=1,submit=0,version="base",prompt=0,times=list(range(1,17)),
                 events=[e[:] for e in events])
        ticks=[dict(at=i,admitted=1,active=int(i<16),queued=0,pending_prefill=0,resident=64,
                    reserved=64,capacity=2048,hits=64,bytes_per_token=16) for i in range(1,17)]
        data=dict(rows=[row],ticks=ticks,transitions=[],initial=dict(hits=0,resident=64),
                  duration=17,peak_rss_bytes=1024)
        with patch.object(a,"TOTAL",1):
            def check():
                return a.audit(data,"baseline",{"base":[events]})
            self.assertEqual(check()["tokens"],16)
            for obj,key,value in [(row,"version","wrong"),(row["events"][2],0,999),
                                  (row["events"][4],2,"stop"),(ticks[-1],"hits",0),
                                  (ticks[2],"reserved",2049),(ticks[3],"admitted",0),
                                  (row["times"],2,1)]:
                old=obj[key]
                obj[key]=value
                with self.assertRaises(ValueError):
                    check()
                obj[key]=old
