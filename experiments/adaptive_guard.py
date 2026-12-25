"""Training-only confidence budgets in raw loss units per replay direction."""
import mlx.core as mx
import numpy as np

def budgets(margins,contrast):
    # Retain one logit of headroom. Spend at most 1% of the remaining
    # margin per step. Bound ordinary CE drift in its own units.
    margins=np.asarray(margins,dtype=np.float64)
    if not np.isfinite(margins).all():
        raise ArithmeticError('nonfinite confidence')
    reserve=np.clip(margins-1.,0.,4.)
    return reserve*np.where(contrast,0.01,0.00025)

def allowance(logits,d,old,pairs,targets,scales):
    ids=mx.array(np.asarray(list(old)+pairs,dtype=np.int32))
    label=targets[ids]
    values=[]
    for c in (0,1):
        z=logits(d,ids,c)
        correct=mx.take_along_axis(z,label[...,None],axis=-1).squeeze(-1)
        other=mx.max(mx.where(mx.arange(z.shape[-1])==label[...,None],-mx.inf,z),axis=-1)
        # Use the weakest teacher-forced token, including the line ending.
        values.append(mx.min(mx.where(scales[ids]>0,correct-other,mx.inf),axis=1))
    margins=np.asarray(mx.concatenate(values))
    kinds=np.tile(np.arange(len(ids))>=len(old),2)
    return margins,budgets(margins,kinds)
