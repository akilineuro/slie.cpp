import unittest
import json
from pathlib import Path
from operand_data import plan,history,prompt,body
from operand_score import grouped,numbers
from steps_score import grade_body

class OperandTests(unittest.TestCase):
    def test_split(self):
        p=plan()
        self.assertEqual([len(rows) for rows in p.values()],[288,144])
        panels = json.loads((Path(__file__).parent / "fixtures/history.json").read_text())["operand_panels"]
        self.assertEqual(len(set(panels)), 22)
        if Path("runs/chain-01/controls.json").exists():
            self.assertEqual(sorted(history()), panels)
        self.assertTrue({'unseen','training'}.isdisjoint(panels))
        self.assertEqual(len({prompt(t) for rows in p.values() for t in rows}),432)
        self.assertFalse({t['domain'] for t in p['train']}&{t['domain'] for t in p['test']})
        self.assertFalse({frozenset((t['a'],t['b'])) for t in p['train']}&
                         {frozenset((t['a'],t['b'])) for t in p['test']})

    def test_crossing(self):
        for rows in plan().values():
            for i,t in enumerate(rows):
                self.assertEqual(t['reverse'],(i//3)%2)
                self.assertEqual(t['wording'],(i//6)%2)
                self.assertEqual(t['role'],(i//12)%2)
                self.assertTrue(all(grade_body(t,body(t).encode()).values()))
                self.assertNotIn(t['ref'],(t['a'],t['b']))
                for k in ('a','b','ref'):
                    if t[k] is not None:
                        self.assertIn(str(t[k]),t['text'])
                swapped=dict(t,a=t['b'],b=t['a'])
                self.assertFalse(grade_body(t,body(swapped).encode())['first'])
                if t['role']:
                    self.assertEqual((t['a'],t['b']),(rows[i-12]['b'],rows[i-12]['a']))
                if i%12:
                    self.assertEqual(body(t),body(rows[i-i%12]))

    def test_groups(self):
        rows=plan()['test']
        all_ids=set(range(144))
        for key,n in [(('ref',),48),(('wording',),72),(('reverse',),72),(('role',),72),
                      (('ref','wording','reverse'),12),(('ref','wording','reverse','role'),6)]:
            self.assertEqual(grouped(rows,all_ids,set(key)),dict(total=n,passed=n))
            self.assertEqual(grouped(rows,all_ids-{0},set(key))['passed'],n-1)

    def test_literal(self):
        self.assertEqual(numbers(b'    step = amount // 12\n    return step % 19\n'),{12,19})
        self.assertEqual(numbers(b'    bad code...'),set())
