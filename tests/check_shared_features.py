"""Standalone NumPy tests for the offline shared-feature debugger."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from shared_features import attribute,N,H,read_rows


class Features(unittest.TestCase):
    def test_projection(self):
        rng=np.random.default_rng(57)
        x,r,contrast,a,b=[rng.normal(size=shape) for shape in [19,7,7,(2,19),(7,2)]]
        base,d=attribute(x,r,contrast,a,b)
        for active in [[],[0],[0,3,5],list(range(19))]:
            residual=r+b@a[:,active]@x[active]
            score=contrast@residual/np.sqrt(np.mean(r*r)+1e-6)
            self.assertAlmostEqual(score,base+d[active].sum())

    def test_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'features'
            examples=[dict(ids=[220])]
            header=np.array([N,2],dtype='<u4').tobytes()
            x=np.zeros((2,N+H),dtype='<f4')
            x[1,N]=11
            raw=header+x.tobytes()
            p.write_bytes(raw)
            (_,a,b),=list(read_rows(p,examples))
            self.assertEqual(a.shape,(2,N))
            self.assertEqual(b[1,0],11)
            x[0,0]=np.nan
            for data in (raw[:-4],raw+b'x',header+x.tobytes(),raw[4:]):
                p.write_bytes(data)
                with self.assertRaises(ValueError):
                    list(read_rows(p,examples))


if __name__=='__main__':
    unittest.main()
