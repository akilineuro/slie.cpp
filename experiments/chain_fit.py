"""One offline fit on training chains and previous successes, using native logits."""
from chain_probe import features,root,models,save,sha256
from recovery_fit import tensors,dtype
import numpy as np
import shutil

def fit_constraints(x,z,t,train,q,scales):
    # Precondition the updates to reduce interference along common feature directions.
    n,d=x.shape
    k=z.shape[1]-1
    gram=x.T@x/n
    basis=np.linalg.solve(gram+.04*np.trace(gram)/d*np.eye(d),x.T).T
    basis/=np.sum(x*basis,axis=1)[:,None]
    u=np.zeros_like(q)
    row=np.arange(n)
    margins=np.where(train,.85,.32)
    rng=np.random.default_rng(432)
    for it in range(500):
        rounded=np.clip(np.rint(q+u/scales),-127,127)
        delta=(rounded-q)*scales
        scores=z.copy()
        scores[:,:k]+=x@delta.T
        scores[row,t]-=margins
        deficit=scores.max(1)-scores[row,t]
        active=np.flatnonzero(deficit>.01)
        bad=np.flatnonzero(deficit>margins)
        if it%20==0 or len(bad)==0:
            print(it,len(active),len(bad),int(train[bad].sum()),round(deficit.max(),4),flush=True)
        if not len(bad) and deficit.max()<.30:
            break
        residual=delta-u
        for i in rng.permutation(active):
            a=t[i]
            v=z[i].copy()
            v[:k]+=(u+residual)@x[i]
            v[a]-=margins[i]
            b=int(v.argmax())
            if a==b: continue
            change=(v[b]-v[a])/(1+int(max(a,b)<k))*basis[i]
            if a<k: u[a]+=change
            if b<k: u[b]-=change
    if len(bad):
        raise ValueError('unsatisfied native constraints')
    return rounded

def run(root=root,models=models,solver=fit_constraints):
    meta,rows=features('fit',root)
    ids=meta['ids']
    k=len(ids)
    train=np.array([meta['rows'][int(m)][int(i)][0]=='train' for m,i in rows[:,:2]])
    x=rows[:,-896:].astype(float)
    z=rows[:,6:7+k].astype(float)
    t=np.array([ids.index(v) if v in ids else k for v in rows[:,3]])
    assert np.allclose(rows[:,5],z[np.arange(len(rows)),t])
    print('positions',len(rows),'training',int(train.sum()),'replay mismatch',int((~train&(rows[:,3]!=rows[:,4])).sum()),flush=True)
    src=models['before']
    info=tensors(src)['output.weight']
    assert info[:2]==['Q8_0','896x151936']
    width=28*dtype.itemsize
    offsets=[int(info[-2])+v*width for v in ids]
    with src.open('rb') as fp:
        raw=[]
        for off in offsets:
            fp.seek(off)
            raw.append(fp.read(width))
    data=np.frombuffer(b''.join(raw),dtype).copy()
    scales=np.repeat(data['s'].astype(float),32).reshape(k,-1)
    q=data['q'].reshape(k,-1).astype(float)
    assert np.max(abs(x@(q*scales).T-z[:,:k]))<.003
    rounded=solver(x,z,t,train,q,scales)
    if isinstance(rounded,tuple):
        rounded,new_scales=rounded
        assert new_scales.shape==data['s'].shape and np.isfinite(new_scales).all() and (new_scales>0).all()
        data['s'][:]=new_scales
    assert np.isfinite(rounded).all() and np.max(abs(rounded))<=127
    data['q'][:]=rounded.reshape(-1,32)
    dst=models['after']
    with src.open('rb') as a,dst.open('xb') as b:
        shutil.copyfileobj(a,b)
        for i,off in enumerate(offsets):
            b.seek(off)
            b.write(data[i*28:(i+1)*28].tobytes())
    a,b=src.read_bytes(),dst.read_bytes()
    prev=0
    for off in offsets:
        assert a[prev:off]==b[prev:off]
        prev=off+width
    assert a[prev:]==b[prev:] and len(a)==len(b)
    save(root/'audit.json',dict(source=sha256(a).hexdigest(),after=sha256(b).hexdigest(),bytes=len(a),
         rows=ids,offsets=offsets,changed=(q!=rounded).sum(1).tolist(),positions=len(rows)))

if __name__=='__main__':
    run()
