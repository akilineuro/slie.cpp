from copy import deepcopy
import unittest
from unittest.mock import patch
from experiments import short_panel
from experiments.analyze_short_cache import differences,validate


class ShortCache(unittest.TestCase):
    def test_independent(self):
        groups = short_panel.panel()
        self.assertEqual(list(map(len,groups.values())),[12,12,8])
        rows = short_panel.PRIMARY
        with patch.object(short_panel,"PRIMARY",rows+[rows[0]]):
            with self.assertRaises(ValueError):
                short_panel.panel()
        with patch.object(short_panel,"PRIMARY",[("x+y",(0,1,1,0,0,0),"another a b find sum")]):
            with self.assertRaises(ValueError):
                short_panel.panel()

    def test_accounting(self):
        spec = dict(examples=["abc"],rendered={"d":"abcd"},slots=256,
                    hits={"d":3},lengths={"d":1,"abcd":4})
        stats = dict(capacity=256,reserved=64,resident=64,active=0,queued=0,
                     pending_prefill=0,processed=1,hits=0)
        row = dict(first=1,end=2,prompt=4,hit=3,generated=[1,2],raw="31")
        event = dict(mode="cached",repeat=0,rows={"d":row},before=stats,
                     after=dict(stats,processed=3,hits=3),ms=3,warm_ms=4)
        self.assertEqual(validate(spec,event,0,"cached"),2)
        for name,value in (("hits",1),("processed",2),("reserved",128),("active",1),
                           ("pending_prefill",1),("resident",0),("queued",1)):
            bad = deepcopy(event)
            bad["after"][name] = value
            with self.assertRaises(ValueError):
                validate(spec,bad,0,"cached")
        for name,value in (("end",4),("first",float("nan")),("hit",0),("prompt",2)):
            bad = deepcopy(event)
            bad["rows"]["d"][name] = value
            with self.assertRaises(ValueError):
                validate(spec,bad,0,"cached")
        for name,value in (("raw","32"),("generated",[2,1])):
            bad = deepcopy(event["rows"])
            bad["d"][name] = value
            self.assertEqual(differences(event["rows"],bad),["d"])
