import unittest
from steps_score import data,body,grade_body,held,prompt,models
from chain_data import plan

class TestSteps(unittest.TestCase):
    def test_split(self):
        banks=data()
        self.assertEqual([len(v) for v in banks.values()],[144,72,72,72])
        for key,rows in plan().items():
            self.assertEqual(banks[key],rows)
        for key,rows in banks.items():
            pairs={(t['first'],t['second']) for t in rows}
            if key=='train':
                self.assertFalse(pairs&held)
            else:
                self.assertEqual(pairs,held)
        prompts=[prompt(t) for rows in banks.values() for t in rows]
        self.assertEqual(len(set(prompts)),360)
        self.assertTrue(all(v.endswith('"""\n') and 'step =' not in v for v in prompts))

    def test_correct(self):
        for rows in data().values():
            for t in rows:
                with self.subTest(name=t['name'],a=t['a'],b=t['b']):
                    self.assertTrue(all(grade_body(t,body(t).encode()).values()))

    def test_ignored_variable(self):
        t=data()['pairs'][0]
        out=grade_body(t,b'    temp = amount // 13\n    return amount // 13 % 4\n')
        self.assertTrue(out['answer'] and out['first'])
        self.assertFalse(out['uses_variable'])
        out=grade_body(t,b'    temp = amount // 13\n    end = temp % 4\n    return end\n')
        self.assertTrue(out['uses_variable'])
        out=grade_body(t,b'    amount //= 13\n    amount %= 4\n    return amount\n')
        self.assertTrue(out['uses_variable'])
        out=grade_body(t,b'    temp = amount // 12\n    return temp % 4\n')
        self.assertTrue(out['second'])
        self.assertFalse(out['answer'] or out['first'])

    def test_rejected(self):
        t=data()['pairs'][0]
        for line in [b'    return __import__("os")',b'    return amount//0',b'    return amount**100',
                     b'    temp = amount//13',b'    return missing',b'    return amount // 13 % 4\nprint(1)']:
            self.assertFalse(grade_body(t,line)['answer'])
