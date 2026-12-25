"""Save or apply a pinned zero-delta mask to original-relative Qwen updates."""
from pathlib import Path
import sys,json,hashlib
import numpy as np

BASE='1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32'
KEYS={f'blk.{i}.attn_{kind}.weight.bin' for i in range(17,21) for kind in ['q','v','output']}


def load(folder):
    if {p.name for p in folder.glob('*.bin')}!=KEYS:
        raise ValueError('expected all 12 R2 attention updates')
    data={}
    for key in sorted(KEYS):
        size=896*(128 if '_v.' in key else 896)
        path=folder/key
        if path.stat().st_size!=size*4:
            raise ValueError(key)
        a=np.fromfile(path,'<f4')
        if not np.isfinite(a).all():
            raise ValueError(key)
        data[key]=a
    return data


def derive(before,after):
    mask={}
    for k,a in before.items():
        idx=np.flatnonzero(a!=after[k])
        if np.any(after[k][idx]!=0):
            raise ValueError('only full reversions allowed')
        mask[k]=idx.tolist()
    return dict(base_sha256=BASE,flat_indices=mask)


def apply(data,lock,out,random_control=False):
    idx=lock['flat_indices']
    if lock['base_sha256']!=BASE or set(idx)!=KEYS:
        raise ValueError('incompatible mask')
    rng=np.random.default_rng(389)
    for k,a in data.items():
        ids=idx[k]
        if any(type(i)!=int or i<0 or i>=a.size for i in ids) or ids!=sorted(set(ids)):
            raise ValueError(k)
        if random_control:
            ids=rng.choice(np.flatnonzero(a),size=len(ids),replace=False)
        a[ids]=0
    out.mkdir()
    for k,a in data.items():
        a.tofile(out/k)


if __name__=='__main__':
    if hashlib.sha256(Path('models/qwen.gguf').read_bytes()).hexdigest()!=BASE:
        raise ValueError('wrong base')
    mode,source,path,dest=sys.argv[1:]
    data=load(Path(source))
    if mode=='derive':
        with Path(dest).open('x') as f:
            json.dump(derive(data,load(Path(path))),f)
    elif mode in ('apply','random'):
        apply(data,json.loads(Path(path).read_text()),Path(dest),mode=='random')
    else:
        raise ValueError(mode)
