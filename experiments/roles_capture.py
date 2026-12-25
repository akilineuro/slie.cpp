"""Capture native decisions. Only prior passes and training rows enter the fit."""
from quantity_roles import *
from retention_trace import tokenize
from chain_probe import features
from recovery_fit import tensors,dtype
import numpy as np
import subprocess

def passes(tag,key):
    previous=read(old/'scores.json')[tag]
    if key.startswith('body.'):
        return previous['body'][key[5:]]['answer']['after']
    if key.startswith('single_'):
        return previous['single'][key[7:]]['after']
    return previous['replay'][key]['after']

def capture(kind):
    banks=read(root/'plan.json')
    targets=tokenize([body(t) for t in banks['train']])
    ids=sorted(set(sum(targets,[])))
    oldmeta=read(old/'fit.json')
    assert oldmeta['ids']==ids
    metadata=[]
    reuse=[]
    with (root/(kind+'.in')).open('x') as f:
        print(len(ids),*ids,file=f)
        for m,(tag,h) in enumerate(headers.items()):
            rows=[]
            cached=[]
            if kind=='current':
                rows.extend(('train',i,prompt(t),y) for i,(t,y) in enumerate(zip(banks['train'],targets,strict=True)))
                lookup={}
                for j,(k,i,y) in enumerate(oldmeta['rows'][m]):
                    alias={'train':'body.train','single':'single_train'}.get(k,k)
                    lookup[alias,i,tuple(y)]=j
                for k,(texts,_) in historical().items():
                    records=read(old/f'after.{k}.{tag}.json')
                    for i in passes(tag,k):
                        y=records[i]['ids']
                        key=(k,i,tuple(y))
                        if key in lookup:
                            cached.append((lookup[key],(k,i,y)))
                        else:
                            rows.append((k,i,texts[i],y))
            else:
                for key in ('transfer','stories'):
                    tasks=banks[key]
                    ys=tokenize([body(t) for t in tasks])
                    rows.extend((key,i,prompt(t),y) for i,(t,y) in enumerate(zip(tasks,ys,strict=True)))
            reuse.append(cached)
            metadata.append([(k,i,y) for k,i,_,y in rows])
            prefix=tokenize([h])[0] if h else []
            print(len(prefix),*prefix,len(rows),file=f)
            for x,(_,_,_,y) in zip(tokenize([r[2] for r in rows]),rows,strict=True):
                print(len(x),*x,len(y),*y,file=f)
    save(root/(kind+'.json'),dict(ids=ids,rows=metadata))
    with (root/(kind+'.in')).open() as f:
        subprocess.check_call([prior/'capture',models['after' if kind=='after' else 'before'],root/(kind+'.bin')],stdin=f)
    print(kind,flush=True)
    if kind=='current':
        merge(reuse)

def merge(reuse,*,old=old,root=root,models=models):
    # Only vocabulary rows changed in the prior edit. Same prompt and token history
    # therefore have identical pre-head features and identical unedited competitors.
    oldmeta,olddata=features('fit',old)
    meta,current=features('current',root)
    assert meta['ids']==oldmeta['ids']
    a=read(old/'audit.json')
    assert a['rows']==meta['ids'] and sha256(models['before'].read_bytes()).hexdigest()==a['after']
    rows=[]
    with models['before'].open('rb') as fp:
        for off in a['offsets']:
            fp.seek(off)
            block=np.frombuffer(fp.read(952),dtype)
            rows.append((block['q']*block['s'][:,None].astype('f')).ravel())
    pieces=[current]
    for m,cached in enumerate(reuse):
        indexes={j:len(meta['rows'][m])+i for i,(j,_) in enumerate(cached)}
        for _,item in cached:
            meta['rows'][m].append(item)
        d=olddata[(olddata[:,0]==m)&np.isin(olddata[:,1],list(indexes))].copy()
        d[:,1]=[indexes[int(i)] for i in d[:,1]]
        k=len(rows)
        d[:,6:6+k]=d[:,-896:]@np.array(rows).T
        indices=np.array([meta['ids'].index(v) if v in meta['ids'] else k for v in d[:,3]])
        d[:,5]=d[np.arange(len(d)),6+indices]
        assert np.all(d[:,6:7+k].argmax(1)==indices)
        d[:,4]=d[:,3]
        pieces.append(d)
    save(root/'fit.json',meta)
    with (root/'fit.bin').open('xb') as f:
        np.concatenate(pieces).tofile(f)
    print('cached rows',sum(map(len,reuse)),flush=True)

if __name__=='__main__':
    for kind in sys.argv[1:]:
        capture(kind)
