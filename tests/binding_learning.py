"""Run with the research interpreter and generated local artifacts."""
import unittest
from binding_data import ROOT,BASELINE,CANDIDATE,BR,panel,practice,stress,final_panel,tokenize,json
from learn_subjects import digest,tensors


def load(path):
    return json.loads(path.read_text())


class BindingChecks(unittest.TestCase):
    def test_split(self):
        rows=panel()
        self.assertEqual(rows,load(ROOT/'panel.json'))
        prompts={r[3] for r in rows}
        self.assertEqual(len(prompts),176)
        b=load(BR/'training.json')
        training=load(ROOT/'training.json')
        self.assertEqual(dict(training[:len(practice())]),dict(practice()))
        self.assertFalse(prompts.intersection(p for p,g in training+b['memberships']))
        self.assertFalse(prompts.intersection(r[3] for r in stress()+final_panel()))
        self.assertFalse(set(map(tuple,tokenize(sorted(prompts)))).intersection(map(tuple,b['neutral'])))
        for i in range(0,176,11):
            for d in [0,2,4]:
                a,c=rows[i+d:i+d+2]
                self.assertNotEqual(a[-1],c[-1])
                if d<4:
                    self.assertEqual(a[3].split('.')[0],c[3].split('.')[0])
                    self.assertNotEqual(a[1],c[1])
                else:
                    self.assertEqual(a[3].replace(a[-1],'_'),c[3].replace(c[-1],'_'))

    def test_export(self):
        a,b=[p/'bridge.gguf' for p in (BASELINE,CANDIDATE)]
        self.assertEqual(digest(b),load(b.with_suffix('.json'))['sha256'])
        table=tensors(a)
        self.assertEqual(table,tensors(b))
        changed=set()
        with a.open('rb') as left,b.open('rb') as right:
            for k,t in table.items():
                offset,size=map(int,t[-2:])
                left.seek(offset)
                right.seek(offset)
                if left.read(size)!=right.read(size):
                    changed.add(k)
        self.assertEqual(changed,{f'blk.{i}.ffn_{k}.weight' for i in [22,23] for k in ['gate','up','down']})

    def test_scores(self):
        scores=load(ROOT/'scores.json')
        records=load(ROOT/'answers.json')
        self.assertEqual(len(records),2032)
        for mode in ['plain','shared']:
            for key in ['test','history','stress','fresh']:
                rows=[r for r in records if r['mode']==mode and
                      (r['bank'] if r['bank'] in ['test','stress','fresh'] else 'history')==key]
                a={i for i,r in enumerate(rows) if r['prior']}
                b={i for i,r in enumerate(rows) if r['now']}
                self.assertEqual([len(rows),len(a),len(b),len(a-b),len(b-a)],scores[key][mode])
            self.assertEqual(scores['fresh'][mode][3],0)


if __name__=='__main__':
    unittest.main()
