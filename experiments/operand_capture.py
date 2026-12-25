"""Collect training decisions and replay histories separately from test diagnostics."""
from operand_data import *
from roles_capture import merge,subprocess,tokenize

def reference(tag):
    s=read(previous/'scores.json')[tag]
    result={k:v['after'] for k,v in s['history'].items() if not k.endswith('.uses_variable')}
    result={k.removesuffix('.answer'):v for k,v in result.items()}
    for k in ('train','transfer','stories'):
        result[k]=s[k]['answer']['after']
    result['control']=read(previous/'control.json')[tag]['answer']['after']
    return result

def capture(kind):
    banks=read(root/'plan.json')
    train=kind=='current'
    bank='train' if train else 'test'
    targets=tokenize([body(t) for t in banks[bank]])
    oldmeta=read(previous/'fit.json')
    ids=oldmeta['ids']
    assert all(len(t)==17 for t in targets)
    if train:assert set(sum(targets,[]))==set(ids)
    metadata=[]
    reuse=[]
    with (root/(kind+'.in')).open('x') as f:
        print(len(ids),*ids,file=f)
        for m,(tag,h) in enumerate(headers.items()):
            rows=[(bank,i,prompt(t),y) for i,(t,y) in enumerate(zip(banks[bank],targets,strict=True))]
            cached=[]
            if train:
                lookup={(k,i,tuple(y)):j for j,(k,i,y) in enumerate(oldmeta['rows'][m])}
                keep=reference(tag)
                for k,(texts,_) in history().items():
                    records=read(previous/f'after.{k}.{tag}.json')
                    for i in keep[k]:
                        y=records[i]['ids']
                        key=k,i,tuple(y)
                        stored='previous.'+k
                        if key in lookup:
                            cached.append((lookup[key],(stored,i,y)))
                        else:
                            rows.append((stored,i,texts[i],y))
            reuse.append(cached)
            metadata.append([(k,i,y) for k,i,_,y in rows])
            prefix=tokenize([h])[0] if h else []
            print(len(prefix),*prefix,len(rows),file=f)
            for x,(_,_,_,y) in zip(tokenize([r[2] for r in rows]),rows,strict=True):
                print(len(x),*x,len(y),*y,file=f)
    save(root/(kind+'.json'),dict(ids=ids,rows=metadata))
    with (root/(kind+'.in')).open() as f:
        subprocess.check_call([prior/'capture',models['after' if kind=='after' else 'before'],root/(kind+'.bin')],stdin=f)
    if train:
        merge(reuse,old=previous,root=root,models=models)
    print(kind,flush=True)

if __name__=='__main__':
    for kind in sys.argv[1:]:
        capture(kind)
