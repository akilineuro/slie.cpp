"""Independent tests of per-example gradients and simultaneous constraints."""
from granular_guard import directions,protect,solve,np,mx
from itertools import combinations


def oracle(x,a):
    candidates=[np.zeros_like(x)]
    for m in range(len(a)+1):
        for ids in combinations(range(len(a)),m):
            c=a[list(ids)]
            y=x-c.T@np.linalg.lstsq(c@c.T,c@x,rcond=1.e-10)[0]
            if np.all(a@y<=1.e-8):
                candidates.append(y)
    return min(candidates,key=lambda y:np.linalg.norm(y-x))


def check():
    rng=np.random.default_rng(449)
    for n in [2,4,6]:
        a=rng.normal(size=(32,n,64))
        a[0,0]=0
        a[1,1]=a[1,0]
        a[2,1]=-a[2,0]
        a/=np.maximum(np.linalg.norm(a,axis=2,keepdims=True),1.e-12)
        x=rng.normal(size=(32,64))
        lam=solve(a@a.transpose(0,2,1),np.einsum('ijk,ik->ij',a,x))
        actual=x-np.einsum('ijk,ij->ik',a,lam)
        np.testing.assert_allclose(actual,np.stack([oracle(p,q) for p,q in zip(x,a)]),atol=1.e-7)
    data=mx.array(rng.normal(size=(10,3,64)).astype('f'))
    w={'weight':mx.array(rng.normal(size=(8,64)).astype('f')*.01)}
    mask={'weight':mx.array(rng.random((8,64))<.3)}
    def loss(d,idx,c):
        y=data[idx]@d['weight'].swapaxes(-1,-2)
        return mx.mean((y-c)**2)
    grad=mx.grad(loss)
    ids=mx.arange(10)
    expected=np.stack([np.asarray(grad(w,ids[i:i+1],c)['weight']*mask['weight']).ravel()
                      for c in [0,1] for i in range(10)])
    for mode in ['skill','example']:
        g=directions(grad,w,ids,mask,mode)
        ref=expected if mode=='example' else expected.reshape(10,2,-1).mean(axis=1)
        np.testing.assert_allclose(np.asarray(g['weight']),ref,atol=1.e-6)
        proposal={'weight':w['weight']+mx.array((rng.normal(size=(8,64))*1.e-4).astype('f'))}
        result,stats=protect(w,proposal,mask,g)
        step=np.asarray(result['weight']-w['weight'])
        assert not step[~np.asarray(mask['weight'])].any()
        assert np.linalg.norm(step)>0
        assert np.max(ref@step.ravel())<=1.e-8
        assert np.max(stats['after'])<=0
    print('96 independent projection checks, separate gradients, paired means, masks and final slopes passed')


if __name__=='__main__':
    check()
