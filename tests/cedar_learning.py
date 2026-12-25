"""Run after the offline trials with the research interpreter."""
import unittest,json
import numpy as np
from cedar_trace import ROOT,PREVIOUS
from context_gguf import q4_tile,MODEL,digest,tensors
from cedar_data import training,heldout
from cedar_calibrate import independent


class ContextLearning(unittest.TestCase):
    def test_tile(self):
        x=np.random.default_rng(3).normal(size=(896,256)).astype('f')
        x[0]=0
        raw=np.frombuffer(q4_tile(x),'u1').reshape(896,144)
        self.assertTrue((raw[:,4:12]==1).all() and (raw[:,12:16]==17).all())
        scale,offset=raw[:,:4].copy().view('<f2').astype('f').T
        q=raw[:,16:].reshape(-1,4,32)
        vals=np.stack([q&15,q>>4],axis=2).reshape(x.shape)
        self.assertTrue((abs(x-(vals*scale[:,None]-offset[:,None]))<=scale[:,None]*.501).all())

    def test_no_overlap(self):
        trained=set(p for p,_ in training())
        new=[p for k,p,g in heldout()+independent()]
        self.assertEqual(len(set(new)),164)
        self.assertFalse(trained.intersection(new))

    def test_intervention(self):
        traces=json.loads((ROOT/'trace.json').read_text())['margins']
        self.assertEqual(traces['original'],traces['restore'])
        self.assertLess(traces['old'][0][0][-1],0)
        for m in [0,1]:
            self.assertEqual(traces['original'][m][0],traces['replay/context'][m][0])
            self.assertEqual(traces['original'][m][1],traces['old'][m][1])

    def test_untouched_weights(self):
        for directory in [ROOT,ROOT/'calibrated',ROOT/'replay']:
            path=directory/'context.gguf'
            meta=json.loads((directory/'manifest.json').read_text())
            self.assertEqual(meta['sha256'],digest(path))
            self.assertEqual(meta['parent'],digest(MODEL))
            table=tensors(path)
            with MODEL.open('rb') as f,path.open('rb') as g:
                for k,t in tensors(MODEL).items():
                    if k.endswith(('.ffn_down.weight','.ffn_gate.weight','.ffn_up.weight')):
                        continue
                    f.seek(int(t[-2]))
                    g.seek(int(table[k][-2]))
                    self.assertEqual(f.read(int(t[-1])),g.read(int(table[k][-1])))


if __name__=='__main__':
    unittest.main()
