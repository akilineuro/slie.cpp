import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from five_data import build,ops,label,problem,verify
from five_score import matrix


class FiveOperations(unittest.TestCase):
    def test_group_order(self):
        train,test=list(build(False)),list(build(True))
        self.assertEqual((len(train),len(test)),(960,180))
        for key in ('block','name','text'):
            self.assertTrue({t[key] for t in test}.isdisjoint(t[key] for t in train))
        for rows in (train,test):
            for i in range(0,len(rows),5):
                group=rows[i:i+5]
                self.assertEqual(tuple(t['op'] for t in group),ops)
                self.assertEqual(len({(t['name'],t['block'],t['domain']) for t in group}),1)
                self.assertEqual(len({t['text'] for t in group}),5)

    def test_matrix(self):
        rows=list(build(True))[:5]
        out=[dict(raw=label(t).encode().hex()) for t in rows]
        self.assertEqual(matrix(rows,out),[[int(i==j) for j in range(6)] for i in range(5)])
        self.assertEqual(matrix(rows,out[1:]+out[:1]),[[int((i+1)%5==j) for j in range(6)] for i in range(5)])
        self.assertEqual(matrix(rows,[dict(raw=b' open("anything")\n'.hex())]*5),[[0]*5+[1]]*5)
        with self.assertRaises(ValueError):
            matrix(rows,out[:-1])

    def test_oracle(self):
        for b in (12,27,59):
            q=[problem(t) for t in build(True) if t['block']==b][:5]
            for x in range(1025):
                ceil,pad,full,left,scale=[t.expected(x) for t in q]
                self.assertEqual(x+pad,ceil*b)
                self.assertEqual(x,full*b+left)
                self.assertTrue(0<=left<b and 0<=pad<b)
                self.assertEqual(ceil-full,int(left>0))
                self.assertEqual(scale,sum([x]*b))
