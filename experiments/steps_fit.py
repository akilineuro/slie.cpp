"""Constrain teacher-forced positions and replay against the same frozen head."""
from steps_data import root,models
from chain_fit import run
import numpy as np

def project(x,z,t,train,q,scales,*,margin=None):
    n,d=x.shape
    k=len(q)
    cov=x.T@x/n
    basis=np.linalg.solve(cov+np.trace(cov)*.06/d*np.eye(d),x.T).T
    basis/=np.sum(x*basis,axis=1)[:,None]
    u=np.zeros_like(q)
    r=np.arange(n)
    if margin is None:
        margin=np.where(train,.85,.38)
    if margin.shape!=(n,) or not np.isfinite(margin).all() or (margin<=0).any():
        raise ValueError("invalid token margins")
    rng=np.random.default_rng(629)
    for it in range(240):
        # Recompute each block's half-precision scale before checking native constraints.
        dense=q*scales+u
        block=(np.abs(dense.reshape(-1,32)).max(1)/127).astype('<f2')
        scale=np.repeat(block.astype(float),32).reshape(q.shape)
        rounded=np.clip(np.rint(dense/scale),-127,127)
        delta=rounded*scale-q*scales
        s=z.copy()
        s[:,:k]+=x@delta.T
        s[r,t]-=margin
        gap=s.max(1)-s[r,t]
        bad=gap>=margin
        if it<10 or it%10==0 or not bad.any():
            print(it,'violations',int(bad.sum()),'replay',int((bad&~train).sum()),
                  'minimum margin',float((margin-gap).min()),flush=True)
        if (margin-gap).min()>.035:
            return rounded,block
        residual=delta-u
        for i in rng.permutation(np.flatnonzero(gap>.025)):
            a=t[i]
            v=z[i].copy()
            v[:k]+=(u+residual)@x[i]
            v[a]-=margin[i]
            b=int(v.argmax())
            if a==b: continue
            shift=.4*(v[b]-v[a])/(1+int(max(a,b)<k))*basis[i]
            if a<k: u[a]+=shift
            if b<k: u[b]-=shift
    raise RuntimeError('did not meet training and replay constraints')

if __name__=='__main__':
    run(root,models,project)
