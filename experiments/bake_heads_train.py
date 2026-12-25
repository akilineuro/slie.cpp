"""Selected-matrix fine tuning of decoded GGUF tensors in a local MLX environment."""
from pathlib import Path
import sys,json,time
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim

dtype=mx.bfloat16
packed='--int4' in sys.argv


def simulated_kv(x):
    # Match the Metal INT4 group width, with a straight-through gradient.
    z=x.astype(mx.float32).reshape(-1,16)
    scale=mx.maximum(mx.max(mx.abs(z),axis=1,keepdims=True)/7.,1e-12)
    approx=(mx.round(z/scale)*scale).reshape(x.shape).astype(x.dtype)
    return x+mx.stop_gradient(approx-x)



def load(root):
    weights={}
    for line in (root/'shapes').read_text().splitlines():
        key,n,m=line.split()
        w=np.fromfile(root/'weights'/(key+'.bin'),'<f4').reshape(int(m),int(n))
        weights[key]=mx.array(w.squeeze()).astype(dtype)
        mx.eval(weights[key])
    return weights


def norm(x,w):
    return mx.fast.rms_norm(x,w,1e-6)


def layer(w,d,i,x,past=None,store=None):
    pre=f'blk.{i}.'
    def mat(name,z):
        name=pre+name+'.weight'
        weight=w[name]
        if name in d:
            weight=(weight.astype(mx.float32)+d[name]).astype(dtype)
        return z@weight.swapaxes(-1,-2)
    b,t,_=x.shape
    u=norm(x,w[pre+'attn_norm.weight'])
    offset=0 if past is None else past[0].shape[2]
    def proj(k):
        z=mat('attn_'+k,u)+w[pre+'attn_'+k+'.bias']
        z=z.reshape(b,t,-1,64).transpose(0,2,1,3)
        if k=='v':
            return z
        return mx.fast.rope(z,64,traditional=False,base=1e6,scale=1.,offset=offset)
    q,k,v=map(proj,'qkv')
    if packed:
        k,v=simulated_kv(k),simulated_kv(v)
    if store is not None:
        store.append((k,v))
    if past is not None:
        k,v=[mx.concatenate([mx.broadcast_to(prefix,(b,2,offset,64)),cur],axis=2)
             for prefix,cur in zip(past,[k,v])]
    y=mx.fast.scaled_dot_product_attention(q,k,v,scale=.125,mask='causal')
    x=x+mat('attn_output',y.transpose(0,2,1,3).reshape(b,t,-1))
    u=norm(x,w[pre+'ffn_norm.weight'])
    g=mat('ffn_gate',u)
    return x+mat('ffn_down',g*mx.sigmoid(g)*mat('ffn_up',u))


def train(root, *, selected=None, recompute=False, epochs=None):
    data=json.loads((root/'data.json').read_text())
    w=load(root)
    rows=data['rows']
    rng=np.random.default_rng(152)
    vocab=np.unique([v for r in rows for v in r['x']+r['y']]+list(range(1000))+list(rng.integers(1000,151936,3000)))
    head=w['output.weight'][mx.array(vocab)]
    T=max(len(r['x'])+len(r['y']) for r in rows)
    L=max(len(r['y']) for r in rows)
    inputs=[]; positions=[]; labels=[]; scales=[]
    for r in rows:
        x,y=r['x'],r['y']
        inputs.append((x+y+[0]*T)[:T])
        positions.append([len(x)-1+j if j<len(y) else 0 for j in range(L)])
        labels.append(np.searchsorted(vocab,y+[0]*(L-len(y))))
        scales.append([r['w']*(1.5 if j==0 or 15<=v<=24 else 1.) for j,v in enumerate(y)]+[0.]*(L-len(y)))
    inputs=mx.array(inputs)
    pos=mx.array(positions)
    targets=mx.array(np.array(labels,dtype=np.int32))
    scales=mx.array(scales)
    depth=sum(key.endswith('.attn_norm.weight') for key in w)
    if selected is None:
        # Legacy reproduction only. Phase C supplies the frozen debugger selection.
        selected=[f'blk.{i}.attn_{kind}.weight' for i in range(17,21) for kind in ('q','v','output')]
    if not selected or len(set(selected))!=len(selected):
        raise ValueError("expected distinct trainable matrices")
    first=min(int(key.split('.')[1]) for key in selected)
    d={key:mx.zeros_like(w[key]).astype(mx.float32) for key in selected}
    repair='--repair' in sys.argv
    resume=repair or '--resume' in sys.argv
    if resume:
        d={key:mx.array(np.fromfile(root.parent/('SLIE-Qwen-Heads' if repair else 'mean')/(key+'.bin'),'<f4').reshape(v.shape)) for key,v in d.items()}
    opt=optim.Adam(learning_rate=6e-6 if repair else 1e-5 if resume else (2.5e-5 if packed else 4e-5))
    past=[]
    x=w['token_embd.weight'][mx.array([data['prefix']])]
    for i in range(depth):
        x=layer(w,{},i,x,store=past)
        mx.eval(x,past[-1])
    print('cached header',x.shape,flush=True)
    contexts=[[None]*depth,past]
    frozen=[]
    for ctx in contexts:
        batches=[]
        for j in range(0,len(rows),16):
            x=w['token_embd.weight'][inputs[j:j+16]]
            for i in range(first):
                x=layer(w,{},i,x,ctx[i])
            mx.eval(x)
            batches.append(x)
        frozen.append(mx.concatenate(batches))
        mx.eval(frozen[-1])
        print('cache',len(frozen),time.time(),flush=True)

    groups={i:[key for key in selected if key.startswith(f'blk.{i}.')] for i in range(first,depth)}
    def loss(d,x,index,ctx):
        for i in range(first,depth):
            if recompute and ctx[i] is not None:
                # Wide-ranging edits backpropagate through many catalog attention maps.
                def block(z,params,i=i):
                    return layer(w,params,i,z,ctx[i])
                x=mx.checkpoint(block)(x,{k:d[k] for k in groups[i]})
            else:
                x=layer(w,d,i,x,ctx[i])
        x=x[mx.arange(len(index))[:,None],pos[index]]
        logits=(norm(x,w['output_norm.weight'])@head.T).astype(mx.float32)
        y=targets[index]
        ce=mx.logsumexp(logits,axis=-1)-mx.take_along_axis(logits,y[...,None],axis=-1).squeeze(-1)
        return (ce*scales[index]).sum()/scales[index].sum()

    grad=mx.value_and_grad(loss)
    if epochs is None:
        epochs=2 if repair else 3 if packed else 4
    for epoch in range(1,epochs+1):
        losses=[]
        order=[(ctx,b) for ctx in [0,1] for b in np.array_split(rng.permutation(len(rows)),40)]
        rng.shuffle(order)
        for step,(c,b) in enumerate(order):
            index=mx.array(b.astype(np.int32))
            l,g=grad(d,frozen[c][index],index,contexts[c])
            g,_=optim.clip_grad_norm(g,1.)
            d=opt.apply_gradients(g,d)
            mx.eval(d,opt.state,l)
            losses.append(l.item())
            if step%10==0:
                print(epoch,step,np.mean(losses),time.time(),flush=True)
            if not np.isfinite(losses[-1]):
                raise ArithmeticError('diverged')
        dest=root/f'e{epoch}'
        dest.mkdir()
        for name,x in d.items():
            np.array(x).astype('<f4').tofile(dest/(name+'.bin'))
        print('epoch',epoch,np.mean(losses),flush=True)


if __name__=='__main__':
    train(Path(sys.argv[1]))
