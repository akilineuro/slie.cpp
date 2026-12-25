"""Learn two decisions on matched five-way examples, with a frozen parent teacher."""
from five_data import root,prior,read,Path,headers,build,ops,problem,verify,label
from concept_train import dataset as previous_training
from retention_trace import tokenize
import bake_heads_train as net
from bake_heads_train import mx,np,optim,layer,norm

def decisions(rows):
    # Names are each one token here. Verify the tokenizer at both branch points.
    labels=[label(t) for t in rows]
    y=tokenize(labels)
    names=[v[0] for v in tokenize([' '+t['name'] for t in rows])]
    ids=tokenize([' (',' (-',' //',' %',' *'])
    assert ids==[[320],[10293],[442],[1018],[353]]
    for i,(t,answer,tokens,name) in enumerate(zip(rows,labels,y,names,strict=True)):
        assert t['op']==ops[i%5] and verify(problem(t),answer.encode())=='pass'
        assert tokens[0]==[320,10293,name,name,name][i%5]
        if i%5>=2:
            assert tokens[1]==[442,1018,353][i%5-2]
    return y,names

def consistency(logits):
    # Compare operation probabilities, never the numeric answer tokens.
    a,b=mx.split(mx.softmax(logits/2,axis=-1),2,axis=0)
    return mx.mean(mx.sum((a-b)**2,axis=1))

def train(crossed=False):
    net.packed=True
    previous=read(root/'plan.json')['train']
    assert previous==list(build(False))
    if crossed:
        from meaning_data import root as experiment,data
        rows=read(experiment/'plan.json')['train']
        assert rows==data()['train']
        initial=root/'student'
        dest=experiment/'candidate'
    else:
        rows=previous
        initial=prior/'balanced'
        dest=root/'student'
    ys,names=decisions(rows)
    xs=tokenize([r['text'] for r in rows])
    oldx,oldy,_,anchors=previous_training(True)
    if crossed:
        oldx=tokenize([t['text'] for t in previous])+oldx
        oldy=decisions(previous)[0]+oldy
        anchors+=len(previous)
    n=len(xs)
    xs+=oldx
    ys+=oldy
    w=net.load(Path('runs/head-bake-01'))
    parent={p.stem:mx.array(np.fromfile(p,'<f4').reshape(w[p.stem].shape)) for p in initial.glob('*.bin')}
    assert len(parent)==12
    rng=np.random.default_rng(1607)
    vocab=np.unique(sum(ys,[])+sum(xs,[])+list(range(1000))+list(rng.integers(1000,151936,3000)))
    def ids(v):
        return mx.array(np.asarray(np.searchsorted(vocab,v),np.int32))
    first=ids([[320,10293,z] for z in names])
    second=ids([442,1018,353])
    head=w['output.weight'][mx.array(vocab)]
    T=max(len(x)+len(y) for x,y in zip(xs,ys))
    L=max(map(len,ys))
    inputs=mx.array([(x+y+[0]*T)[:T] for x,y in zip(xs,ys)])
    pos=mx.array([[len(x)-1+j if j<len(y) else 0 for j in range(L)] for x,y in zip(xs,ys)])
    labels=ids([y+[0]*(L-len(y)) for y in ys])
    scales=mx.array([[float(j<len(y))/len(y) for j in range(L)] for y in ys])
    past=[]
    x=w['token_embd.weight'][mx.array(tokenize([headers['catalog']]))]
    for i in range(24):
        x=layer(w,parent,i,x,store=past)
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
    print('cached',n,len(oldx),flush=True)

    def logits(d,index,c):
        x=frozen[c][index]
        for i in range(17,24):
            x=layer(w,d,i,x,contexts[c][i])
        x=x[mx.arange(len(index))[:,None],pos[index]]
        return (norm(x,w['output_norm.weight'])@head.T).astype(mx.float32)

    def margin(z,correct):
        right=mx.take_along_axis(z,correct[:,None],axis=1)
        return mx.where(mx.arange(3)==correct[:,None],0.,mx.maximum(0.,3.+z-right)).sum(axis=1).mean()

    def loss(d,index,c,teacher):
        z=logits(d,index,c)
        idx=index[:10]
        pred=z[:10]
        ce=mx.logsumexp(pred,axis=-1)-mx.take_along_axis(pred,labels[idx][...,None],axis=-1).squeeze(-1)
        a=mx.take_along_axis(pred[:,0],first[idx],axis=1)
        b=pred[:,1,:][mx.array([2,3,4,7,8,9])][:,second]
        contrast=margin(a,mx.array([0,1,2,2,2]*2))+margin(b,mx.array([0,1,2]*2))
        q=z[10:]/2
        kl=(mx.exp(teacher)*(teacher-q+mx.logsumexp(q,axis=-1,keepdims=True))).sum(axis=-1)
        penalty=.25*(consistency(a)+consistency(b)) if crossed else 0.
        return (ce*scales[idx]).sum()/10+.045*contrast+penalty+(20 if crossed else 10)*(kl*scales[index[10:]]).sum()/len(q)

    d=parent
    opt=optim.Adam(learning_rate=3e-6 if crossed else 5e-6)
    grad=mx.value_and_grad(loss)
    for epoch in range(2):
        losses=[]
        if crossed:
            order=[(c,np.array([2*j,2*j+1])) for c in (0,1) for j in rng.permutation(n//10)]
        else:
            order=[(c,p) for c in (0,1) for p in rng.permutation(n//5).reshape(-1,2)]
        rng.shuffle(order)
        for c,p in order:
            batch=(5*p[:,None]+np.arange(5)).ravel()
            replay=np.r_[rng.choice(anchors,4,replace=False),rng.choice(np.arange(anchors,len(oldx)),6,replace=False)]
            idx=mx.array(np.r_[batch,n+replay].astype('int32'))
            t=logits(parent,idx[10:],c)/2
            teacher=t-mx.logsumexp(t,axis=-1,keepdims=True)
            l,g=grad(d,idx,c,teacher)
            g,_=optim.clip_grad_norm(g,1.)
            d=opt.apply_gradients(g,d)
            mx.eval(d,opt.state,l)
            losses.append(l.item())
        assert np.isfinite(losses).all()
        print(epoch+1,len(losses),float(np.mean(losses)),flush=True)
    dest.mkdir()
    for k,v in d.items():
        np.asarray(v).astype('<f4').tofile(dest/(k+'.bin'))

if __name__=='__main__':
    import sys
    train('--crossed' in sys.argv)
