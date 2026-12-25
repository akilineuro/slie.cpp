import unittest

from experiments.audit_retrieval import validate
from experiments.metal_retrieval import fixtures, score


class Retrieval(unittest.TestCase):
    def setUp(self):
        pairs = fixtures()
        self.assertEqual(len(set(name for name,_ in pairs)),24)
        self.assertEqual(len(set(value for _,value in pairs)),24)
        self.gold = [v.encode().hex() for _,v in pairs]

    def test_exact_order_and_depth(self):
        self.assertEqual(score(self.gold),dict(early=8,middle=8,late=8))
        self.gold[2],self.gold[17] = self.gold[17],self.gold[2]
        self.gold[10] = "20"+self.gold[10]
        self.assertEqual(score(self.gold),dict(early=7,middle=7,late=7))
        with self.assertRaises(ValueError):
            score(self.gold[1:])

    def test_invalid_record(self):
        stats = dict(capacity=2048,bytes_per_token=6912,reserved=512,resident=512,queued=0,
                     active=0,hits=24*512,peak_active=24,batches=3)
        row = dict(length=512,kv_format="int8",arena_bytes=2048*6912,burst=stats,
                   first_tick_resident=2048,ticks_ms=[1,2,3],submit_ms=1,setup_seconds=1,
                   outputs_hex=self.gold,correct=score(self.gold))
        self.assertEqual(validate(row,512,"int8"),[8,8,8])
        for change in (dict(burst={**stats,"hits":0}),dict(correct={}),dict(first_tick_resident=512),
                       dict(ticks_ms=[1,2,float("nan")]),dict(arena_bytes=1)):
            with self.assertRaises(ValueError):
                validate({**row,**change},512,"int8")
