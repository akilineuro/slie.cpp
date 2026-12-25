"""Run using the offline MLX research environment."""
import unittest
from unittest.mock import patch
from learn_subjects import np, pack, unpack, examples, digest, ORIGINAL, MODEL
from knowledge_trial import ROOT, world, json
from knowledge_protect import protect, fresh


class Learning(unittest.TestCase):
    def test_input(self):
        for invalid in [[], [{}], [dict(subject=' ',prompt='a',response='a')]]:
            with self.assertRaises(ValueError):
                examples(invalid)
        with patch('learn_subjects.tokenize', return_value=[[12,34]]):
            with self.assertRaises(ValueError):
                examples([dict(subject='x',prompt='x',response='y')])
        with self.assertRaises(ValueError):
            examples([dict(subject=' Otto',prompt='Hi Otto',response=s) for s in (' yes',' no')])
        with self.assertRaises(ValueError):
            examples([dict(subject=' Otto',prompt='Hi Peter',response=' yes')])

    def test_quantization(self):
        x = np.random.default_rng(0).normal(size=(16,896)).astype('f')*.02
        x[1] = 0
        self.assertEqual(len(pack(x)),16*616)
        self.assertLess(np.abs(unpack(pack(x))-x).max(),.0035)
        with self.assertRaises(ValueError):
            pack(np.full((1,896),np.nan))

    def test_separation(self):
        for shift in (0,3):
            _,held = world(shift)
            train = protect(shift)
            subjects,_ = examples(train)
            self.assertEqual(len(subjects),16)
            for kind,_,_,query,gold in held+fresh(shift):
                if kind not in ('membership','seal','chain'):
                    self.assertNotIn(query,[r['prompt'] for r in train])
            for i in range(0,len(held),13):
                agent = held[i][3].split()[1]
                color = held[i+1][4]
                for row in train:
                    if agent in row['prompt'].split():
                        self.assertNotIn(color,row['response'].split())
        a,b = fresh(0),fresh(3)
        self.assertEqual([x[3] for x in a],[x[3] for x in b])
        self.assertTrue(all(x[4]!=y[4] for x,y in zip(a,b) if x[0]=='link'))

    def test_saved(self):
        self.assertEqual(digest(MODEL),ORIGINAL)
        for name in ['learned','swapped','protected','alternate']:
            manifest=json.loads((ROOT/(name+'.manifest.json')).read_text())
            self.assertEqual(manifest['parent'],ORIGINAL)
            self.assertEqual(manifest['source'],digest(ROOT/(name+'.train')))
            self.assertEqual(manifest['sha256'],digest(ROOT/(name+'.gguf')))
            self.assertEqual(len(manifest['rows']),16)


if __name__=='__main__':
    unittest.main()
