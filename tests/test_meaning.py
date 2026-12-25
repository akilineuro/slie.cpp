"""Factorial split integrity, correct answer grouping and distractor tests."""
import unittest
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from meaning_data import data,label,ops,problem,verify,historical
from meaning_score import diagnose

class Meaning(unittest.TestCase):
    def test_frozen_groups(self):
        d=data()
        # The public fixture keeps only fingerprints of the synthetic prompt archive.
        before = set(json.loads((Path(__file__).parent / "fixtures/history.json").read_text())["meaning_prompts"])
        self.assertEqual(len(before), 954)
        if Path("runs/five-01/plan.json").exists():
            self.assertEqual(before, {hashlib.sha256(t["text"].encode()).hexdigest()
                                      for rows in historical().values() for t in rows})
        for bank in d.values():
            self.assertTrue(before.isdisjoint(hashlib.sha256(t['text'].encode()).hexdigest() for t in bank))
            for i in range(0,len(bank),5):
                a=bank[i:i+5]
                self.assertEqual(tuple(t['op'] for t in a),ops)
                self.assertEqual(len({(t['block'],t['ref'],t['name']) for t in a}),1)
            for i in range(0,len(bank),10):
                for j in range(5):
                    a,b=bank[i+j],bank[i+j+5]
                    self.assertNotEqual(a['block'],b['block'])
                    self.assertEqual(a['name'],b['name'])
                    self.assertEqual(a['op'],b['op'])
        for k in ('name','block'):
            self.assertTrue({t[k] for t in d['train']}.isdisjoint(t[k] for t in d['test']))

    def test_factorial(self):
        rows=data()['test']
        for j in range(0,len(rows),30):
            for i in range(5):
                a=rows[j+i:j+30:5]
                self.assertEqual([(t['block'],t['ref']) for t in a],
                                 [(k,r) for r in (0,39,84) for k in (17,62)])
                self.assertEqual(len({t['text'].replace(str(t['block']),'K').replace(
                    'Reference '+str(t['ref'])+'. ','') for t in a}),1)

    def test_distractor(self):
        rows=data()['test'][:30]
        def answer(t):
            return dict(raw=label(t).encode().hex())
        rec=list(map(answer,rows))
        result=diagnose(rows,rec)
        self.assertEqual((result['all_five'],result['all_refs'],result['both_capacities'],result['all_six']),
                         (6,10,15,5))
        rec[10]=answer(dict(rows[10],block=39))
        rec[1]=answer(rows[0])
        result=diagnose(rows,rec)
        self.assertEqual(result['errors'],dict(different_operation=1,reference_as_capacity=1))
        self.assertEqual(result['all_six'],3)
