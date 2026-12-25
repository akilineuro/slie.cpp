"""Average the first two rehearsal checkpoints to smooth the final weight step."""
from pathlib import Path
import numpy as np
import sys


def average(root, *, selected=None):
    out=root/'mean'
    source=root/'rehearsal'
    if selected is None:
        names=[f'blk.{i}.attn_{kind}.weight.bin' for i in range(17,21) for kind in ['q','v','output']]
    else:
        names=[key+'.bin' for key in selected]
        for epoch in ('e1','e2'):
            if set(names)!={p.name for p in (source/epoch).glob('*.bin')}:
                raise ValueError('checkpoint does not match selection')
    deltas={}
    for name in names:
        x,y=[np.fromfile(source/epoch/name,'<f4') for epoch in ('e1','e2')]
        if x.shape!=y.shape or not np.isfinite(x+y).all():
            raise ValueError(name)
        deltas[name]=(x+y)*.5
    out.mkdir()
    for name,x in deltas.items():
        x.tofile(out/name)


if __name__=='__main__':
    average(Path(sys.argv[1]))
