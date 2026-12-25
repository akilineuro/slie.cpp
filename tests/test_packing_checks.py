import json
import time
import unittest
from dataclasses import replace
from slie_cpp.packing_checks import Packing, Permit, admit, verify


class PackingChecks(unittest.TestCase):
    def setUp(self):
        self.task=Packing('size',7,'pad',0)
        self.permit=Permit('local',int(time.time())+60,True)

    def test_boundary(self):
        for op in ('ceil','pad','full','left','scale'):
            t=replace(self.task,op=op)
            self.assertEqual(verify(t,t.correction().encode()),'pass')
        self.assertEqual(verify(self.task,b' 7 - size % 7\n'),'fail')
        self.assertEqual(verify(self.task,b' (7-size%7)%7\n'),'pass')
        self.assertEqual(verify(self.task,b' (-size)%7 + size//1024\n'),'fail')

    def test_unknown(self):
        for text in [b' open("private")\n',b' __import__("os").system("bad")\n',
                     b' size.__class__\n',b' 1/0\n',b' 123**123\n',b' 2//0\n',
                     b' True\n',b' -size %7 # secret\n',b' 0',b' 0\xff\n',b' 1'*500]:
            self.assertEqual(verify(self.task,text),'unknown')
            self.assertIsNone(self.admit(text,text))

    def admit(self,a,b,**kw):
        return admit(self.task,a,b,scope='local',permit=kw.pop('permit',self.permit),**kw)

    def test_denial(self):
        x=b' 1\n'
        for p in [None,Permit('local',self.permit.expires),replace(self.permit,consent=1),
                  replace(self.permit,scope='different'),replace(self.permit,expires=0)]:
            self.assertIsNone(self.admit(x,x,permit=p))
        self.assertIsNone(self.admit(x,b' 0\n'))
        self.assertIsNone(self.admit(x,x,replay=True))
        y=self.task.correction().encode()
        self.assertIsNone(self.admit(y,y))
        self.assertTrue(self.admit(y,y,replay=True))

    def test_no_text_carryover(self):
        marker='private-test-marker-950'
        raw=(' 0\n'+marker).encode()
        record=self.admit(raw,raw)
        self.assertIsNotNone(record)
        self.assertNotIn(marker,json.dumps(record))
        for name in (marker,'token','secret','size\nprint(0)'):
            with self.assertRaises(ValueError):
                replace(self.task,name=name)
