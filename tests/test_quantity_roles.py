import unittest
from itertools import product
from quantity_roles import plan,ops,body,prompt,train_domains,test_domains
from roles_score import matched,grade_body

class RoleChecks(unittest.TestCase):
    def test_banks(self):
        banks=plan()
        self.assertEqual([len(v) for v in banks.values()],[432,108,108])
        self.assertEqual(len({prompt(t) for rows in banks.values() for t in rows}),648)
        self.assertFalse(set(train_domains)&set(test_domains))
        for bank,rows in banks.items():
            for j in range(0,len(rows),9):
                group=rows[j:j+9]
                self.assertEqual([(t['first'],t['second']) for t in group],list(product(ops,repeat=2)))
                self.assertEqual(len({(t['a'],t['b'],t['name']) for t in group}),1)
                self.assertEqual(len({prompt(t) for t in group}),9)
            if bank!='train':
                for field in ('a','b','style'):
                    self.assertFalse({t[field] for t in banks['train']}&{t[field] for t in rows})

    def test_outcomes(self):
        for rows in plan().values():
            for t in rows:
                self.assertTrue(grade_body(t,body(t).encode())['uses_variable'])
        r=plan()['stories'][:9]
        self.assertEqual(matched(r,set(range(9)))['nine'],1)
        self.assertEqual(matched(r,set(range(8)))['followups'],2)
        self.assertEqual(matched(r,set(range(8)))['nine'],0)

    def test_wrong_roles(self):
        r=plan()['stories'][:9]
        for i,t in enumerate(r):
            self.assertFalse(grade_body(t,body(r[(i+3)%9]).encode())['first'])
            self.assertFalse(grade_body(t,body(r[(i+1)%9]).encode())['second'])
            swapped=dict(t,a=t['b'],b=t['a'])
            self.assertFalse(grade_body(t,body(swapped).encode())['uses_variable'])
