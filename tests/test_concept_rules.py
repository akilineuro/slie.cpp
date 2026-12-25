"""The two questions share inputs and have different mathematical invariants."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from concept_data import plan,problem,target,verify
from concept_score import hits

class Concepts(unittest.TestCase):
    def test_splits(self):
        groups=plan()
        for key in ('block','name'):
            sets=[{t[key] for t in examples} for examples in groups.values()]
            self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
        for bank in groups.values():
            for a,b in zip(bank[::2],bank[1::2],strict=True):
                self.assertEqual((a['name'],a['block']),(b['name'],b['block']))
                self.assertEqual((a['op'],b['op']),('ceil','pad'))
                self.assertNotEqual(a['text'],b['text'])

    def test_invariants(self):
        for group in plan().values():
            for k in {t['block'] for t in group}:
                a,b=[problem(next(t for t in group if t['op']==op and t['block']==k))
                     for op in ('ceil','pad')]
                for x in range(1025):
                    count,padding=a.expected(x),b.expected(x)
                    self.assertTrue((count-1)*k < x <= count*k)
                    self.assertTrue(0<=padding<k and x+padding==count*k)

    def test_scoring(self):
        a,b=plan()['fresh'][:2]
        for t in (a,b):
            self.assertEqual(verify(problem(t),target(t).encode()),'pass')
        def record(t):
            return dict(raw=target(t).encode().hex())
        self.assertEqual(hits('fresh',[a,b],[record(a),record(b)]),({0,1},[],[]))
        self.assertEqual(hits('fresh',[a,b],[record(b),record(a)]),(set(),[0,1],[]))
        with self.assertRaises(ValueError):
            hits('fresh',[a,b],[record(a)])

    def test_variable_capacity(self):
        from concept_variable import check
        self.assertTrue(check('size','cap','ceil',b' (size + cap - 1) // cap\n'))
        self.assertTrue(check('size','cap','pad',b' (-size) % cap\n'))
        for bad in (b' (-size)%2\n',b' (-size)%cap + size//1024\n',b' foo(cap)\n',b' (-size)%cap + cap//16\n'):
            self.assertFalse(check('size','cap','pad',bad))

    def test_five_way(self):
        from concept_neighbors import rows,label
        a,b=list(rows(False)),list(rows(True))
        self.assertEqual((len(a),len(b)),(480,120))
        self.assertEqual(len({r['text'] for r in a+b}),600)
        for k in ('name','block'):
            self.assertTrue({r[k] for r in a}.isdisjoint(r[k] for r in b))
        for r in b:
            self.assertEqual(verify(problem(r),label(r).encode()),'pass')
