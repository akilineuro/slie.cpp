"""Offline margin correction of three Q8_0 output rows with fixed scales."""
import numpy as np
from recovery_data import *
from bake_heads_weights import tensors
import shutil

ids=[320,10293,353]
dtype=np.dtype([('s','<f2'),('q','i1',32)])

def project(x,logits,targets):
    # Competitor 3 is the strongest uneditable logit. Its gradient is zero.
    eye=np.vstack([np.eye(3),np.zeros(3)])
    row=np.arange(len(x))
    keep=np.ones(logits.shape,bool)
    keep[row,targets]=False
    norms=(x*x).sum(1)
    u=np.zeros((3,x.shape[1]))
    # Project onto violated half spaces. Recheck every constraint each sweep.
    for it in range(500):
        z=logits.copy()
        z[:,:3]+=x@u.T
        deficit=np.where(keep,z-z[row,targets,None]+.32,-np.inf)
        if deficit.max()<.01:
            break
        for i in np.flatnonzero(deficit.max(1)>0):
            v=logits[i].copy()
            v[:3]+=u@x[i]
            t=targets[i]
            v[t]-=.32
            c=int(v.argmax())
            if c!=t:
                g=eye[t]-eye[c]
                u+=((v[c]-v[t])/(norms[i]*(g@g)))*g[:,None]*x[i]
    print('sweeps',it+1,'max deficit',deficit.max(),flush=True)
    return u

def fit():
    p=read(root/'positions.json')
    f=np.fromfile(root/'features','<f4').reshape(len(p),902)
    x=f[:,:896].astype(float)
    z=f[:,-4:].astype(float)
    targets=np.array([ids.index(t['target']) if t['target'] in ids else 3 for t in p])
    assert all(t['target']==v[-5] or t['repair'] for t,v in zip(p,f))
    assert np.allclose(z[np.arange(len(p)),targets],f[:,-6])
    src=models['before']
    meta=tensors(src)['output.weight']
    assert meta[:2]==['Q8_0','896x151936']
    width=28*dtype.itemsize
    offsets=[int(meta[-2])+t*width for t in ids]
    with src.open('rb') as fp:
        raw=[]
        for off in offsets:
            fp.seek(off)
            raw.append(fp.read(width))
    data=np.frombuffer(b''.join(raw),dtype).copy()
    scales=np.repeat(data['s'].astype(float),32).reshape(3,-1)
    q=data['q'].reshape(3,-1).astype(float)
    assert np.max(abs(x@(q*scales).T-z[:,:3]))<.002
    u=project(x,z,targets)
    rounded=np.clip(np.rint(q+u/scales),-127,127)
    data['q'][:]=rounded.reshape(-1,32)
    scores=z.copy()
    scores[:,:3]+=x@((rounded-q)*scales).T
    bad=np.flatnonzero(scores.argmax(1)!=targets)
    print('misses',len(bad),'changed bytes',int(np.sum(q!=rounded)),flush=True)
    for i in bad[:8]:
        print(p[i])
    dst=models['repair']
    with src.open('rb') as a,dst.open('xb') as b:
        shutil.copyfileobj(a,b)
        for i,off in enumerate(offsets):
            b.seek(off)
            b.write(data[i*28:(i+1)*28].tobytes())
    a,b=src.read_bytes(),dst.read_bytes()
    prev=0
    for off in sorted(offsets):
        assert a[prev:off]==b[prev:off]
        prev=off+width
    assert a[prev:]==b[prev:]
    save(root/'audit.json',dict(source=sha256(a).hexdigest(),repair=sha256(b).hexdigest(),
         rows=ids,offsets=offsets,changed=(q!=rounded).sum(1).tolist(),misses=bad.tolist()))

if __name__=='__main__':
    fit()
