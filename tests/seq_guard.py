"""Audit actual exported weights, cumulative locks, and disjoint evaluation data."""
from pathlib import Path
import numpy as np
import sys,json,hashlib
from bake_heads_weights import tensors,raw

root=Path('runs/sequence-guard-01')


def audit(mode):
    original=Path('models/qwen.gguf')
    assert hashlib.sha256(original.read_bytes()).hexdigest()=='1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32'
    src=tensors(original)
    previous={}
    locks={}
    names={f'blk.{i}.attn_{k}.weight' for i in range(17,21) for k in ['q','v','output']}
    for stage in range(1,4):
        name=mode+str(stage)
        model=root/f'{name}.gguf'
        assert hashlib.sha256(model.read_bytes()).hexdigest()==(root/f'{name}.sha256').read_text().strip()
        dest=tensors(model)
        assert src.keys()==dest.keys() and len(dest)==291
        count=0
        with original.open('rb') as a,model.open('rb') as b,np.load(root/f'{name}.mask.npz') as masks:
            assert set(masks.files)==names
            for key,t in src.items():
                u=dest[key]
                assert t[1:3]==u[1:3]
                if key not in names:
                    assert t[0]==u[0] and raw(a,t)==raw(b,u)
                    continue
                base=np.fromfile(root/'weights'/(key+'.bin'),'<f4')
                delta=np.fromfile(root/name/(key+'.bin'),'<f4')
                actual=np.frombuffer(raw(b,u),'<f4')
                assert u[0]=='F32' and np.isfinite(actual).all() and np.array_equal(actual,base+delta)
                mask=np.unpackbits(masks[key]).astype(bool)
                assert len(mask)==len(base)
                assert mask.sum()==(0 if mode=='free' else stage*(len(base)//10))
                old=previous.get(key,np.zeros_like(delta))
                if stage>1:
                    assert np.all(mask[locks[key]])
                assert np.array_equal(delta[mask],old[mask])
                assert np.any(delta!=old)
                count+=int(mask.sum())
                previous[key]=delta
                locks[key]=mask
        print(name,count,'protected, export verified',flush=True)


if __name__=='__main__':
    for mode in sys.argv[1:] or ['guard','free','random']:
        audit(mode)
