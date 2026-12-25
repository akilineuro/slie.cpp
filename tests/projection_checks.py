"""Independent CPU active-set solution for the MLX two-constraint projector."""
import numpy as np
from gradient_guard import project,guard,mx


def closest(x,a,b):
    A=np.stack([a,b]).astype(np.float64)
    candidates=[np.zeros_like(x)]
    for subset in ([],[0],[1],[0,1]):
        C=A[subset]
        y=x-C.T@np.linalg.lstsq(C@C.T,C@x,rcond=1.e-10)[0]
        if np.all(A@y<=1.e-8):
            candidates.append(y)
    return min(candidates,key=lambda z:np.linalg.norm(x-z))


def test():
    rng=np.random.default_rng(172)
    x,a,b=rng.normal(size=(3,384,64)).astype('f')
    a[:12]=0
    b[8:20]=0
    b[20:40]=a[20:40]
    b[40:60]=-a[40:60]
    x[60:70]=0
    expected=np.stack([closest(*row) for row in zip(x,a,b)])
    y,c=project(*map(mx.array,[x,a,b]))
    y=np.asarray(y)
    np.testing.assert_allclose(y,expected,rtol=1.e-5,atol=3.e-6)
    assert np.array_equal(y[~np.asarray(c)[:,0]],x[~np.asarray(c)[:,0]])
    mask=rng.random(x.shape)<.3
    start=rng.normal(size=x.shape).astype('f')*.0001
    res,stats=guard(*[dict(k=mx.array(z)) for z in [start,start+x*1.e-5,mask,a,b]])
    actual=np.asarray(res['k'])-start
    assert not actual[~mask].any()
    for old in (a,b):
        dot=(old*actual).sum(axis=1)
        assert dot.max()<1.e-8
    print('384 independent constrained projections and masked update passed')


if __name__=='__main__':
    test()
