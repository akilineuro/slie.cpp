from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_queue import score


class QueueTrialTests(unittest.TestCase):
    def setUp(self):
        source=[[i,"aa",None] for i in range(15)]+[[15,"aa","length"]]
        self.refs={"base":[source]}
        self.row=dict(submit=0,queue=.5,active=.25,times=list(range(1,17)),
                      events=[event[:] for event in source])
        self.record=dict(rows=[self.row],duration=16,
                         ticks=[dict(at=t,admitted=1,active=int(t<16),queued=0,
                                     pending_prefill=0,resident=192,reserved=192,
                                     capacity=2048,hits=71) for t in range(1,17)])

    def score(self):
        return score(self.record,self.refs,1,cached=[71],pinned=192)

    def test_separate_timing(self):
        result=self.score()
        self.assertEqual((result["queue"],result["active"],result["first"]),(500,250,1000))
        self.assertEqual(result["tokens_s"],1)

    def test_invalid_traffic(self):
        for obj,key,invalid in ((self.row,"active",.75),(self.row,"queue",-1),
                                (self.row["events"][3],0,999),(self.row["times"],6,4),
                                (self.record["ticks"][-1],"hits",64),
                                (self.record["ticks"][-1],"reserved",256),
                                (self.record["ticks"][4],"admitted",2)):
            old=obj[key]
            obj[key]=invalid
            with self.assertRaises(ValueError):
                self.score()
            obj[key]=old
