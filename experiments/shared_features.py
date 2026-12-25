"""Attribute flips to FFN input coordinates of a specific rank-two edit."""
from pathlib import Path
import functools
import hashlib
import json
import sys
import numpy as np
from fit_decisions import weight

OLD=Path('runs/bake-01')
N,H=4864,896


def save(path,record):
    with path.open('x') as f:
        json.dump(record,f,indent=2,allow_nan=False)


def read_rows(path,examples):
    with path.open('rb') as f:
        if int.from_bytes(f.read(4),'little')!=N:
            raise ValueError('expected 4864 features')
        for ex in examples:
            count=int.from_bytes(f.read(4),'little')
            if count!=1+len(ex['ids']) or count>64:
                raise ValueError('feature alignment')
            row=np.fromfile(f,'<f4',count*(N+H)).reshape(count,N+H).astype(float)
            if not np.isfinite(row).all():
                raise ValueError('nonfinite features')
            yield ex,row[:,:N],row[:,N:]
        if f.read(1):
            raise ValueError('trailing data')


def cases(root):
    for tag in ('plain','prefix'):
        examples=json.loads((root/f'{tag}.json').read_text())
        for ex,x,r in read_rows(root/f'{tag}.bin',examples):
            yield dict(ex,context=tag),x,r


def factors():
    path=OLD/'spacing.bin'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads((OLD/'spacing.manifest.json').read_text())['factors']:
        raise ValueError('unexpected spacing factors')
    w=np.fromfile(path,'<f4').astype(float)
    return w[:2*N].reshape(2,N),w[2*N:].reshape(H,2)


def write(root,name,a,b):
    if a.shape!=(2,N) or b.shape!=(H,2) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('factor shape or value')
    with (root/f'{name}.bin').open('xb') as f:
        a.astype('<f4').tofile(f)
        b.astype('<f4').tofile(f)


def attribute(x,r,contrast,a,b):
    # For a fixed history final RMS is a common positive denominator. Divide
    # by the original RMS for comparison, never use this as a probability.
    rms=np.sqrt(np.mean(r*r)+1e-6)
    delta=x*((contrast@b)@a)/rms
    if not np.isclose(delta.sum(),contrast@(b@(a@x))/rms,atol=1e-8):
        raise ArithmeticError('decomposition error')
    return float(contrast@r/rms),delta


def debug(root):
    a,b=factors()
    norm=weight('output_norm.weight',0)
    @functools.lru_cache(None)
    def head(token):
        return weight('output.weight',token)*norm
    entries=[]
    contributions=[]
    for ex,x,r in cases(root):
        j=ex['step']
        if j is None or ex['effect'] not in ('loss','gain'):
            continue
        gap,delta=attribute(x[j],r[j],head(ex['after'])-head(ex['before']),a,b)
        entries.append(dict(ex,base=gap,edited=gap+delta.sum()))
        contributions.append(delta)
    d=np.array(contributions)
    gain=np.array([e['effect']=='gain' and e['step']==0 and e['after']==220 and e['task'][0]==0 for e in entries])
    loss=np.array([e['effect']=='loss' and e['step']==0 and e['after']==220 and e['task'][0]==2 for e in entries])
    if min(gain.sum(),loss.sum())<5:
        raise ValueError('insufficient contrasts')
    g,l=d[gain].mean(0),d[loss].mean(0)
    overlap=np.minimum(g,l)
    if (overlap>0).sum()<32:
        raise ValueError('insufficient shared features')
    top=np.argsort(-overlap)[:32]
    random=np.random.default_rng(71).choice(N,32,replace=False)
    gaps=np.array([e['edited'] for e in entries])
    records={}
    for label,indices in [('shared',top),('random',random)]:
        cut=d[:,indices].sum(1)
        mask=a.copy()
        mask[:,indices]=0
        write(root,label,mask,b)
        records[label]=dict(indices=indices.tolist())
        for group,select in [('gain',gain),('loss',loss)]:
            records[label][group]=dict(count=int(select.sum()),mean_removed=float(cut[select].mean()),
                reversed=int(((gaps>0)&(gaps-cut<0)&select).sum()))
        for e,v in zip(entries,cut):
            e[label]=e['edited']-v
    np.savez_compressed(root/'contributions.npz',delta=d,gain=gain,loss=loss)
    result=dict(rows=entries,groups=records,shared=[dict(index=int(i),gain=g[i],loss=l[i]) for i in top],
                matched=sum(bool(e['base']<0<e['edited']) for e in entries))
    save(root/'trace.json',result)
    print(len(entries),result['matched'],records,result['shared'][:5],flush=True)


if __name__=='__main__':
    debug(Path(sys.argv[1]))
