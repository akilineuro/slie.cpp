import unittest
from chain_score import plan,ops,held,evaluate,label,sign,calc
from chain_control import controls
from chain_data import old_label
from recovery_score import combined,outcome

class ChainTests(unittest.TestCase):
    def test_split(self):
        p=plan()
        self.assertEqual([len(r) for r in p.values()],[144,72,72])
        sentences=[t['text'] for rows in p.values() for t in rows]
        self.assertEqual(len(set(sentences)),288)
        for split,rows in p.items():
            pairs={(t['first'],t['second']) for t in rows}
            self.assertEqual(pairs,held if split!='train' else {(i,j) for i in ops for j in ops}-held)
        self.assertFalse({t['a'] for t in p['train']}&{t['a'] for t in p['pairs']})

    def test_equivalence(self):
        for r in [*plan().values(),controls()]:
            for t in r:
                self.assertEqual(evaluate(t,label(t).encode()),'pass')
        for t in combined():
            self.assertEqual(outcome(t,old_label(t).encode()),'pass')

    def test_offline(self):
        t=plan()['pairs'][0]
        self.assertEqual((t['first'],t['second']),('full','left'))
        self.assertEqual(evaluate(t,b'amount//13'),'first_only')
        self.assertEqual(evaluate(t,b'amount//13*13%4'),'pass')
        self.assertNotEqual(evaluate(dict(t,a=14),b'amount//14*14%4'),'pass')
        for bad in [b'amount / 13',b'print(42)',b'amount//0',b'1;2',b'amount ** 10']:
            self.assertEqual(evaluate(t,bad),'unsupported')

    def test_control(self):
        p=plan()
        training={t['text'] for t in p['train']}
        for t in controls():
            self.assertNotIn(t['text'],training)
            first,second=t['text'].split('. Then ')
            self.assertTrue(any(s.startswith(first+'. Then ') for s in training))
            self.assertTrue(any(s.endswith('. Then '+second) for s in training))
