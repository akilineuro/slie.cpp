"""Post-fit checks for the two-block experiment. Use the research interpreter."""
import unittest
from bridge_data import ROOT,PARENT,AGENTS,NEW,SEALS,json,np,training,fresh,all_cases
from bridge_final import final_panel
from bridge_bound import challenge
from learn_subjects import tensors,digest

FINAL=ROOT/'final'


class InternalCombination(unittest.TestCase):
    def test_separation(self):
        train=json.loads((ROOT/'training.json').read_text())
        self.assertEqual(train['memberships'],list(map(list,training())))
        for prompt,guild in train['memberships']:
            self.assertFalse(set(prompt.lower().split())&set(SEALS))
        rows=final_panel()
        self.assertEqual(json.loads((FINAL/'panel.json').read_text()),rows)
        earlier={p for p,g in training()}|{x[3] for x in fresh()+challenge()}
        earlier.update(x[3] for bank in all_cases().values() for x in bank)
        self.assertFalse({x[3] for x in rows}&earlier)
        self.assertEqual(len({x[3] for x in rows}),112)
        for n in NEW:
            self.assertEqual(sum(x[2]==n and x[0]=='novel' for x in rows),4)
        self.assertEqual(len(set(NEW+AGENTS)),16)

    def test_controls(self):
        p=PARENT/'context.gguf'
        base=np.memmap(p,'u1',mode='r')
        table=tensors(p)
        files={}
        for name in ('bridge','rotated','ablated'):
            path=FINAL/(name+'.gguf')
            meta=json.loads(path.with_suffix('.json').read_text())
            self.assertEqual(meta['sha256'],digest(path))
            self.assertEqual(table,tensors(path))
            files[name]=np.memmap(path,'u1',mode='r')
            self.assertEqual(len(base),len(files[name]))
        for name,reference,blocks in [('bridge',base,[22,23]),('rotated',files['bridge'],[23]),
                                       ('ablated',files['bridge'],[22])]:
            actual=files[name]
            allowed=[]
            for i in blocks:
                if name!='rotated':
                    for kind in ('up','gate'):
                        t=table[f'blk.{i}.ffn_{kind}.weight']
                        start=int(t[-2])+616*(4864+32)
                        allowed.append((start,start+616*(16 if i==22 else 8)))
                t=table[f'blk.{i}.ffn_down.weight']
                start=int(t[-2])
                for row in range(896):
                    pos=start+(row*20+19)*144
                    allowed.append((pos,pos+144))
                    if i==23:
                        self.assertTrue(np.array_equal(actual[pos:pos+16],reference[pos:pos+16]))
                        self.assertTrue(np.array_equal(actual[pos+16:pos+144]&15,reference[pos+16:pos+144]&15))
                        self.assertTrue(np.array_equal(actual[pos+24:pos+144],reference[pos+24:pos+144]))
            start=0
            for a,b in sorted(allowed):
                self.assertTrue(np.array_equal(actual[start:a],reference[start:a]))
                start=b
            self.assertTrue(np.array_equal(actual[start:],reference[start:]))
            self.assertFalse(np.array_equal(actual,reference))

    def test_internal_state(self):
        states=json.loads((FINAL/'states.json').read_text())
        self.assertEqual(len(states),224)
        for row in states:
            self.assertEqual(row['written'],row['expected'])
            self.assertEqual(row['decoded'],row['expected'])


if __name__=='__main__':
    unittest.main()
