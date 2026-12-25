"""Check batched parameter gradients against independent Qwen block calls."""
from bake_heads_train import mx,np,Path,layer,dtype
from granular_guard import directions

src=Path('runs/head-bake-01')
prev=Path('runs/sequence-guard-01')


def check():
    w={}
    for line in (src/'shapes').read_text().splitlines():
        k,n,m=line.split()
        if k.startswith('blk.17.'):
            x=np.fromfile(src/'weights'/(k+'.bin'),'<f4').reshape(int(m),int(n))
            w[k]=mx.array(x.squeeze()).astype(dtype)
    with np.load(prev/'guard3.mask.npz') as masks:
        locked={k:mx.array(np.unpackbits(masks[k]).reshape(w[k].shape).astype(bool))
                for k in masks.files if k.startswith('blk.17.')}
    d={k:mx.array(np.fromfile(prev/'guard3'/(k+'.bin'),'<f4').reshape(w[k].shape)) for k in locked}
    rng=np.random.default_rng(311)
    h=mx.array(rng.normal(size=(4,12,896)).astype('f')).astype(dtype)
    cache=[]
    layer(w,d,17,h[:1],store=cache)
    def loss(x,ids,c):
        y=layer(w,x,17,h[ids],cache[0] if c else None)
        return (y.astype(mx.float32)**2).mean()
    grad=mx.grad(loss)
    actual=directions(grad,d,mx.arange(4),locked,'example')
    scores=[]
    for i in range(8):
        ref=grad(d,mx.array([i%4]),i//4)
        for k in d:
            a=np.asarray(actual[k][i])
            b=np.asarray(ref[k]*locked[k]).ravel()
            scores.append(float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))))
    print('Minimum gradient cosine across 24 comparisons',min(scores))
    assert min(scores)>.99


if __name__=='__main__':
    check()
