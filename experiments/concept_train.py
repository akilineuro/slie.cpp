"""Paired rule supervision plus distillation at unrelated synthetic code examples."""
from concept_data import root,read,save,headers,problem,verify,target,Path,plan
from retention_trace import tokenize
import bake_heads_train as net
from bake_heads_train import mx,np,optim,layer,norm

def dataset(neighbors=False):
    data=read(root/'plan.json')
    assert data==plan()
    pairs=data['train']
    texts=[t['text'] for t in pairs]
    targets=[target(t) for t in pairs]
    assert all(verify(problem(t),y.encode())=='pass' for t,y in zip(pairs,targets,strict=True))
    rng=np.random.default_rng(923)
    old=read(Path('runs/reuse-01/train.json'))
    anchors=[]
    for skill in ('wrap','anchor','scope','slice','bits','grid'):
        bank=[r for r in old if r['skill']==skill]
        anchors.extend(bank[j] for j in rng.choice(len(bank),32,replace=False))
    assert set(texts+[r['text'] for r in anchors]).isdisjoint(
        r['text'] for r in read(Path('runs/granular-01/test.json'))+data['dev']+data['fresh']+read(root/'legacy.json'))
    if neighbors:
        from concept_neighbors import label
        extra=read(root/'neighbors.json')['train']
        texts.extend(t['text'] for t in extra)
        targets.extend(label(t) for t in extra)
    xs=tokenize(texts)+[r['x'] for r in anchors]
    ys=tokenize(targets)+[r['y'] for r in anchors]
    assert all(y[0]==[320,10293][j%2] for j,y in enumerate(ys[:len(pairs)]))
    return xs,ys,len(pairs),len(texts)

def train(neighbors=False):
    net.packed=True
    xs,ys,n,end=dataset(neighbors)
    w=net.load(Path('runs/head-bake-01'))
    rng=np.random.default_rng(502)
    vocab=np.unique(sum(ys,[])+sum(xs,[])+list(range(1000))+list(rng.integers(1000,151936,3000)))
    head=w['output.weight'][mx.array(vocab)]
    maxlen=max(len(x)+len(y) for x,y in zip(xs,ys))
    width=max(map(len,ys))
    inputs=mx.array([(x+y+[0]*maxlen)[:maxlen] for x,y in zip(xs,ys)])
    pos=mx.array([[len(x)-1+j if j<len(y) else 0 for j in range(width)] for x,y in zip(xs,ys)])
    labels=mx.array(np.asarray([np.searchsorted(vocab,y+[0]*(width-len(y))) for y in ys],np.int32))
    scales=mx.array([[float(j<len(y))/len(y) for j in range(width)] for y in ys])
    cols=mx.array(np.searchsorted(vocab,[320,10293]).astype('int32'))
    past=[]
    x=w['token_embd.weight'][mx.array(tokenize([headers['catalog']]))]
    for i in range(24):
        x=layer(w,{},i,x,store=past)
        mx.eval(x,past[-1])
    contexts=[[None]*24,past]
    frozen=[]
    for ctx in contexts:
        parts=[]
        for low in range(0,len(xs),16):
            x=w['token_embd.weight'][inputs[low:low+16]]
            for i in range(17):
                x=layer(w,{},i,x,ctx[i])
            mx.eval(x)
            parts.append(x)
        frozen.append(mx.concatenate(parts))
        mx.eval(frozen[-1])

    def logits(d,index,c):
        x=frozen[c][index]
        for i in range(17,24):
            x=layer(w,d,i,x,contexts[c][i])
        x=x[mx.arange(len(index))[:,None],pos[index]]
        return (norm(x,w['output_norm.weight'])@head.T).astype(mx.float32)

    split=13 if neighbors else 8
    def loss(d,index,c,teacher):
        z=logits(d,index,c)
        pred=z[:split]
        ce=mx.logsumexp(pred,axis=-1)-mx.take_along_axis(pred,labels[index[:split]][...,None],axis=-1).squeeze(-1)
        # A matched pair must prefer opposite first tokens by a margin.
        a=pred[:8,0,:][:,cols]
        gap=a[:,0]-a[:,1]
        contrast=mx.maximum(0.,3.-gap[::2]).mean()+mx.maximum(0.,3.+gap[1::2]).mean()
        q=z[split:]/2
        kl=(mx.exp(teacher)*(teacher-q+mx.logsumexp(q,axis=-1,keepdims=True))).sum(axis=-1)
        return (ce*scales[index[:split]]).sum()/split+.05*contrast+6*(kl*scales[index[split:]]).sum()/len(q)

    d={k:mx.zeros_like(v).astype(mx.float32) for k,v in w.items()
       if k in {f'blk.{j}.attn_{m}.weight' for j in range(17,21) for m in ['q','v','output']}}
    assert len(d)==12
    opt=optim.Adam(learning_rate=1.25e-5)
    grad=mx.value_and_grad(loss)
    for epoch in range(3):
        losses=[]
        order=[(c,p) for c in (0,1) for p in rng.permutation(n//2).reshape(-1,4)]
        rng.shuffle(order)
        extra_order=rng.permutation((end-n)//5)
        for step,(c,p) in enumerate(order):
            batch=np.stack([2*p,2*p+1],axis=1).ravel()
            if neighbors:
                batch=np.append(batch,n+5*extra_order[step]+np.arange(5))
            ids=np.append(batch,rng.choice(np.arange(end,len(xs)),8,replace=False))
            idx=mx.array(ids.astype('int32'))
            t=logits({},idx[split:],c)/2
            teacher=t-mx.logsumexp(t,axis=-1,keepdims=True)
            l,g=grad(d,idx,c,teacher)
            g,_=optim.clip_grad_norm(g,1.)
            d=opt.apply_gradients(g,d)
            mx.eval(d,opt.state,l)
            losses.append(l.item())
        assert np.isfinite(losses).all()
        print(epoch+1,len(losses),float(np.mean(losses)),flush=True)
    dest=root/('balanced' if neighbors else 'principle')
    dest.mkdir()
    for k,v in d.items():
        np.asarray(v).astype('<f4').tofile(dest/(k+'.bin'))

if __name__=='__main__':
    import sys
    train("--neighbors" in sys.argv)
