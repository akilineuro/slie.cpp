import unittest
from recovery_score import combined,truth,outcome
from recovery_parts import parts

class RecoveryTests(unittest.TestCase):
    def test_composition(self):
        rows=list(combined())
        self.assertEqual(len({t['text'] for t in rows}),96)
        for t in rows:
            a,b,x=t['a'],t['b'],t['name']
            expected=dict(ceilceil=f'({x}+{a*b-1})//{a*b}',
                          ceilpad=f'(-(({x}+{a-1})//{a}))%{b}',
                          fullleft=f'({x}//{a})%{b}',fullscale=f'({x}//{a})*{a}')
            self.assertEqual(outcome(t,expected[t['op']].encode()),'pass')
            self.assertEqual(outcome(t,f'{x}//{a}'.encode()),'wrong')

    def test_boundaries(self):
        first=list(combined())[:4]
        self.assertEqual([truth(t,0) for t in first],[0]*4)
        self.assertEqual([truth(t,60) for t in first],[1,0,0,60])
        self.assertEqual([truth(t,157) for t in first],[3,1,3,156])

    def test_unsupported(self):
        for raw in [b'',b'unknown',b'amount/12',b'amount**100',b'amount//0',
                    b'print(1)',b'amount.__class__',b'1;2']:
            self.assertEqual(outcome(next(combined()),raw),'unsupported')

    def test_components(self):
        rows=list(parts())
        self.assertEqual(len(rows),144)
        for j,t in enumerate(list(combined())[::4]):
            p=rows[6*j:6*j+6]
            self.assertEqual([r['op'] for r in p],['ceil','full','ceil','pad','left','scale'])
            self.assertEqual([r['block'] for r in p],[t[k] for k in 'aabbba'])
            self.assertTrue(all(r['name']==t['name'] for r in p))
