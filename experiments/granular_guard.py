"""Jointly constrain each attention matrix using per-skill or per-example losses."""
import mlx.core as mx
import numpy as np
from gradient_guard import project


def solve(gram,slopes):
    """Dual coordinate descent on batched half-space projections."""
    mult=np.zeros_like(slopes,dtype=np.float64)
    residual=slopes.astype(np.float64).copy()
    for _ in range(128):
        for j in range(slopes.shape[1]):
            change=np.maximum(-mult[:,j],residual[:,j]/np.maximum(gram[:,j,j],1.e-12))
            residual-=change[:,None]*gram[:,j,:]
            mult[:,j]+=change
        if np.max(np.abs(np.where(mult>1.e-10,residual,np.maximum(0,residual))))<1.e-9:
            break
    return mult


def directions(debugger,d,index,masks,mode):
    # Each batch member has a separate differentiable copy of every delta.
    # Duplicating the input to grad (outside differentiation) avoids summing
    # parameter gradients across examples. Pairs belong to the same skill.
    dirs={k:[] for k in d}
    for c in [0,1]:
        for j in range(0,len(index),4):
            ids=index[j:j+4]
            batch={k:mx.broadcast_to(v,(len(ids),*v.shape)) for k,v in d.items()}
            g=debugger(batch,ids,c)
            for k,x in g.items():
                part=x.reshape(len(ids),-1)*len(ids)
                if mode=='skill':
                    part=part.reshape(-1,2,part.shape[1]).mean(axis=1)
                dirs[k].append(mx.where(masks[k].reshape(1,-1),part,0.))
            mx.eval([v[-1] for v in dirs.values()])
    return {k:mx.concatenate(v) for k,v in dirs.items()}


def protect(current,proposal,masks,grads,budget=None):
    # Preserve the earlier 64-coordinate preconditioner, then impose all
    # individual constraints jointly across each complete masked matrix.
    norms=[]
    rows={}; steps={}; init=[]; local=[]; grams=[]
    for k,x in current.items():
        a=grads[k]
        pair=a.reshape(2,len(a)//2,-1).mean(axis=1).reshape(2,-1,64)
        step=mx.where(masks[k],proposal[k]-x,0.).reshape(-1,64)
        fixed,_=project(step,pair[0],pair[1])
        norm=mx.sqrt(mx.maximum(mx.sum(a*a,axis=1,keepdims=True),1.e-30))
        norms.append(norm[:,0])
        g=a/norm
        rows[k]=g
        steps[k]=fixed.reshape(-1)
        grams.append(g@g.T)
        init.append(g@step.reshape(-1))
        local.append(g@steps[k])
    gram,before,pre=[np.asarray(mx.stack(v)).astype('float64') for v in (grams,init,local)]
    # Small inward margin to tolerate float32 rounding. Zero normals impose no constraint.
    margin=1.e-9*(np.diagonal(gram,axis1=1,axis2=2)>.5)
    limit=np.zeros_like(pre)
    if budget is not None:
        if budget.shape!=(pre.shape[1],) or not np.isfinite(budget).all() or np.any(budget<0):
            raise ValueError('invalid adaptive allowance')
        # Constraints are normalized separately for each matrix.
        scale=np.asarray(mx.stack(norms)).astype(np.float64)
        limit=budget[None,:]/(len(current)*scale)
    lam=solve(gram,pre+margin-limit)
    proposed={}; post=[]
    for i,(k,x) in enumerate(current.items()):
        z=steps[k]-mx.array(lam[i].astype('f'))@rows[k]
        proposed[k]=mx.where(masks[k],x+z.reshape(x.shape),x)
        post.append(rows[k]@(proposed[k]-x).reshape(-1))
    after=np.asarray(mx.stack(post)).copy()
    if not all(np.isfinite(z).all() for z in (before,pre,after)):
        raise ArithmeticError('invalid direction')
    rejected=[]
    for i,k in enumerate(current):
        if np.any(after[i]>limit[i]):
            proposed[k]=current[k]
            after[i]=0
            rejected.append(k)
    stats=dict(before=before.tolist(),local=pre.tolist(),after=after.tolist(),rejected=rejected)
    if budget is not None:
        stats.update(limit=limit.tolist(),raw_after=(after*scale).sum(axis=0).tolist())
    return proposed,stats
