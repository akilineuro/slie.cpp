"""Offline margin debugger. Inputs are past first answers, never generation-time hints."""
from pathlib import Path
import json, subprocess, sys
import bake_heads_train as net
from bake_heads_train import mx,np

source=Path('runs/granular-01')
guard=Path('runs/sequence-guard-01/guard3')
root=Path('runs/retention-01')
def read(p):
    return json.loads(p.read_text())

def tokenize(prompts):
    raw='\n'.join(s.encode().hex() for s in prompts)
    out=subprocess.check_output(['build-base-debug/slie','tokenize-batch','models/qwen.gguf'],input=raw,text=True)
    return [list(map(int,s.split())) for s in out.splitlines()]

def cases():
    tasks=read(source/'prompts.json')
    scores=read(source/'scores.json')
    for tag in ('plain','catalog'):
        ids=scores['example5.'+tag]['groups']['old']['lost']
        stages=[read(source/f'{stage}.{tag}.json') for stage in ('start','example4','example5')]
        for i,tokens in zip(ids,tokenize([tasks[i] for i in ids]),strict=True):
            a,b,c=[s[i]['ids'] for s in stages]
            j=next(n for n,(x,y) in enumerate(zip(a,c)) if x!=y)
            yield dict(tag=tag,index=i,prompt=tokens,common=a[:j],good=a[j],bad=c[j],stage4=b[j])

def contrast():
    # Regressions found on the plain development panel after the first lock.
    tasks=read(source/'prompts.json')
    ids=[31,55]
    for i,prompt in zip(ids,tokenize([tasks[i] for i in ids]),strict=True):
        a=read(source/'example5.plain.json')[i]['ids']
        b=read(root/'lock2048.plain.json')[i]['ids']
        j=next(n for n,(x,y) in enumerate(zip(a,b)) if x!=y)
        yield dict(tag='plain',index=i,prompt=prompt,common=a[:j],good=a[j],bad=b[j])

def trace(counter=False):
    net.packed=True
    net.dtype=mx.float32
    w=net.load(Path('runs/head-bake-01'))
    keys=sorted(p.stem for p in guard.glob('*.bin'))
    def state(path):
        return {k:mx.array(np.fromfile(path/(k+'.bin'),'<f4').reshape(w[k].shape)) for k in keys}
    old,mid,new=map(state,[guard,source/'example4',source/'example5'])
    prefix=read(source/'catalog.json')
    records=list(contrast() if counter else cases())
    if not counter:
        (root/'probes.json').write_text(json.dumps(records))
        with (root/'inputs').open('w') as out:
            for tag,ids in [('plain',[]),('catalog',prefix)]:
                print(len(ids),*ids,file=out)
                rows=[p for p in records if p['tag']==tag]
                print(len(rows),file=out)
                for p in rows:
                    print(p['index'],p['good'],p['bad'],len(p['prompt']),*p['prompt'],
                          len(p['common']),*p['common'],file=out)
    # Cache through the last frozen block. Recompute each checkpoint's
    # header in the trainable blocks before measuring the suffix.
    past=[]
    x=w['token_embd.weight'][mx.array([prefix])]
    for i in range(17):
        x=net.layer(w,{},i,x,store=past)
        mx.eval(x,past[-1])
    contexts=[]
    for d in (old,mid,new):
        ctx=[None]*17
        h=x
        for i in range(17,24):
            h=net.layer(w,d,i,h,store=ctx)
            mx.eval(h,ctx[-1])
        contexts.append(ctx)
    for rec in records:
        packed=rec['tag']=='catalog'
        h=w['token_embd.weight'][mx.array([rec['prompt']+rec['common']])]
        for i in range(17):
            h=net.layer(w,{},i,h,past[i] if packed else None)
        mx.eval(h)
        def margin(d,ctx):
            y=h
            for i in range(17,24):
                y=net.layer(w,d,i,y,ctx[i] if packed else None)
            z=net.norm(y[:,-1,:],w['output_norm.weight'])
            return (z*(w['output.weight'][rec['good']]-w['output.weight'][rec['bad']])).sum()
        rec['proxy']=[margin(d,ctx).item() for d,ctx in zip((old,mid,new),contexts)]
        # Straight-through INT4 gradients are a ranking heuristic. Hold
        # each prefix fixed in the backward pass. Native trials decide.
        grads=mx.grad(lambda d:margin(d,contexts[-1]))(new)
        mx.eval(grads)
        scores={k:np.asarray((old[k]-new[k])*grads[k]) for k in keys}
        assert all(np.isfinite(a).all() for a in scores.values())
        np.savez(root/f"impact-{rec['index']}.npz",**scores)
        rec['by_matrix']={k:float(v.sum()) for k,v in scores.items()}
        print(rec['index'],rec['proxy'],sorted(rec['by_matrix'].items(),key=lambda t:-t[1])[:4],flush=True)
    (root/('contrast.json' if counter else 'trace.json')).write_text(json.dumps(records,indent=2))
if __name__=='__main__':
    trace('--contrast' in sys.argv)
