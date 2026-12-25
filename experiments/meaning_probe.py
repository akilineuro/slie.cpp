"""Crossed probes on development domains. No test prompts or inference interventions."""
from meaning_data import label,root,parent,headers,Path,save,group,domains,NAMES
from retention_trace import tokenize
from bake_heads_train import mx,np
import bake_heads_train as net
import sys

def diagnostics():
    return [t for i,domain in enumerate(domains)
            for b in (13,45) for ref in (26,58)
            for t in group(domain,NAMES[i%6],b,ref,i%2)]

def measure(state):
    # [domain, capacity, ID, requested operation, hidden]
    x=state.reshape(8,2,2,5,-1)
    x=x-x.mean(axis=(1,2,3),keepdims=True)
    result={}
    for axis,key in enumerate(('capacity','reference','operation'),1):
        other=tuple(i for i in (1,2,3) if i!=axis)
        means=x.mean(axis=other,keepdims=True)
        centers=means[:4].mean(axis=0).reshape(x.shape[axis],-1)
        centers/=np.maximum(np.linalg.norm(centers,axis=1,keepdims=True),1e-8)
        y=x[4:]
        pred=(y@centers.T).argmax(-1)
        actual=np.indices(pred.shape)[axis]
        result[key]=dict(correct=int((pred==actual).sum()),fraction=float(np.mean(means**2)/np.mean(x**2)))
    return result

def probe(name,tag,w,digit=False):
    d={}
    folder={'parent':parent/'student','candidate':root/'candidate'}[name]
    for f in folder.glob('*.bin'):
        d[f.stem]=mx.array(np.fromfile(f,'<f4').reshape(w[f.stem].shape))
    assert len(d)==12
    ctx=[None]*24
    if tag=='catalog':
        h=w['token_embd.weight'][mx.array(tokenize([headers[tag]]))]
        ctx=[]
        for i in range(24):
            h=net.layer(w,d,i,h,store=ctx)
            mx.eval(h,ctx[-1])
    rows=diagnostics()
    prompts=tokenize([t['text'] for t in rows])
    if digit:
        prefix=tokenize([label(t) for t in rows])
        for prompt,completion,t in zip(prompts,prefix,rows,strict=True):
            j=next(i for i,a in enumerate(completion) if 15<=a<=24)
            assert completion[j:j+2]==[15+int(c) for c in str(t['block'])]
            prompt.extend(completion[:j])
    args=tokenize([' '+t['name'] for t in rows])
    T=max(map(len,prompts))+1
    ix=mx.arange(len(rows))
    pos=mx.array([len(p)-1 for p in prompts])
    arg=mx.array([a[0] for a in args])
    x=w['token_embd.weight'][mx.array([(p+a+[0]*T)[:T] for p,a in zip(prompts,args)])]
    states={}
    report={}
    for j in range(24):
        x=net.layer(w,d,j,x,ctx[j])
        mx.eval(x)
        report[j+1]=measure(np.asarray(x[ix,pos].astype(mx.float32)))
        if j+1 in (12,17,19,21,23):
            states[j+1]=x
    def choice(h):
        head=w['output.weight']
        a=net.norm(h[ix,pos],w['output_norm.weight']).astype(mx.float32)
        if digit:
            return np.asarray(mx.argmax(a@head[15:25].astype(mx.float32).T,axis=1))
        b=net.norm(h[ix,pos+1],w['output_norm.weight']).astype(mx.float32)
        f=mx.concatenate((a@head[mx.array([320,10293])].astype(mx.float32).T,
                          (a*head[arg].astype(mx.float32)).sum(axis=1,keepdims=True)),axis=1)
        g=b@head[mx.array([442,1018,353])].astype(mx.float32).T
        return np.asarray(mx.where(mx.argmax(f,axis=1)<2,mx.argmax(f,axis=1),2+mx.argmax(g,axis=1)))
    original=choice(x)
    ids=np.arange(len(rows)).reshape(8,2,2,5)
    changed={}
    expected=np.array([t['block']//10 for t in rows]) if digit else np.arange(len(rows))%5
    follow={}
    for j,h in states.items():
        result={}
        for axis,key in enumerate(('capacity','reference','operation'),1):
            donor=mx.array(np.roll(ids,-1,axis=axis).ravel().astype(np.int32))
            # Keep the actual prompt fixed. Replace only the last state before the probed decision.
            replacement=h[donor,pos[donor]]
            y=mx.where((mx.arange(T)[None,:]==pos[:,None])[:,:,None],replacement[:,None,:],h)
            for k in range(j,24):
                y=net.layer(w,d,k,y,ctx[k])
            pred=choice(y)
            result[key]=int((pred!=original).sum())
            follow.setdefault(j,{})[key]=int((pred==expected[np.asarray(donor)]).sum())
        changed[j]=result
    kind='digit' if digit else 'probe'
    save(root/f'{name}.{tag}.{kind}.json',dict(layers=report,flips=changed,correct=int((original==expected).sum()),donor=follow))
    print(name,tag,report[19],changed,flush=True)

if __name__=='__main__':
    net.packed=True
    w=net.load(Path('runs/head-bake-01'))
    for name in [n for n in sys.argv[1:] if n!="--digit"]:
        for tag in headers:
            probe(name,tag,w,"--digit" in sys.argv)
