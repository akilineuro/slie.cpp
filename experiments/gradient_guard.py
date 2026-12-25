"""Project a masked Adam displacement against old-task gradients in two contexts."""
import mlx.core as mx


def dot(a,b):
    return (a*b).sum(axis=-1,keepdims=True)


def unit(a):
    return a/mx.sqrt(mx.maximum(dot(a,a),1.e-30))


def project(step,a,b):
    # The closest feasible vector is unchanged, on one face, or on both.
    u,v=unit(a),unit(b)
    da,db=dot(step,u),dot(step,v)
    first=step-da*u
    second=step-db*v
    t=v-dot(v,u)*u
    # A roundoff residual from parallel gradients is not a second direction.
    t=mx.where(dot(t,t)>1.e-10,unit(t),0.)
    both=first-dot(first,t)*t
    conflict=(da>0)|(db>0)
    fixed=mx.where((da>0)&(dot(first,v)<=0),first,
                   mx.where((db>0)&(dot(second,u)<=0),second,both))
    return mx.where(conflict,fixed,step),conflict


def guard(current,proposal,masks,plain,catalog,width=64):
    result={}
    stats=[]
    for k,x in current.items():
        def masked(z):
            return mx.where(masks[k],z,0.).reshape(-1,width)
        step=masked(proposal[k]-x)
        a,b=masked(plain[k]),masked(catalog[k])
        fixed,conflict=project(step,a,b)
        # Recheck on the actual rounded FP32 displacement. Suppress any
        # block with residual violations above the relative tolerance.
        candidate=x+fixed.reshape(x.shape)
        actual=(candidate-x).reshape(-1,width)
        tol=1.e-5*mx.sqrt(dot(step,step))
        reject=(dot(actual,unit(a))>tol)|(dot(actual,unit(b))>tol)
        value=mx.where(reject,x.reshape(-1,width),candidate.reshape(-1,width))
        result[k]=value.reshape(x.shape)
        final=value-x.reshape(-1,width)
        stats.append(mx.stack([mx.sum(z.astype(mx.float32)) for z in
            [dot(step,step)>0,conflict,reject,dot(step,a),dot(step,b),
             dot(final,a),dot(final,b),dot(step,step),dot(final,final)]]))
    return result,mx.stack(stats)
