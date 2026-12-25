"""Linear layer probes. No generated tokens or grading data in the router."""
import numpy as np
import json,sys
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def traces(folder,tag):
    n=len(read(folder/'prompts.json'))
    x=np.memmap(folder/f'{tag}.bin',dtype='<f4',mode='r')
    if x.size!=n*72*896:
        raise ValueError('incomplete capture')
    return x.reshape(n,72,896)


def fit(root):
    y=np.tile(read(root/'labels.json'),2)
    labels=np.stack([y==1,y==-1,y==0],axis=1).astype(float)
    source=[traces(root/'train',tag) for tag in ['plain','prefix']]
    weights=[]
    for site in range(72):
        x=np.vstack([t[:,site] for t in source]).astype(float)
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        x=np.column_stack([x,np.ones(len(x))])
        g=x@x.T
        reg=.015*np.mean(np.diag(g)-g.mean())
        weights.append(x.T@np.linalg.solve(g+reg*np.eye(len(g)),labels))
    np.save(root/'probe.npy',np.stack(weights))


def scores(root,name,tag):
    x=traces(root/name,tag)
    w=np.load(root/'probe.npy',allow_pickle=False)
    z=np.einsum('bsh,shc->bsc',x,w[:,:-1])/np.linalg.norm(x,axis=2,keepdims=True)+w[:,-1]
    if not np.isfinite(z).all():
        raise ValueError('invalid trace')
    return z


def inspect(root):
    z=np.concatenate([scores(root,'unseen',tag) for tag in ['plain','prefix']])
    idx=np.arange(len(z))%8
    for i in range(24):
        row=[]
        for j in range(3):
            x=z[:,3*i+j]
            direction=x[:,0]-x[:,1]
            right=(direction>0)==(idx%2==0)
            row.append([int(right[idx<6].sum()),int(right[(idx==4)|(idx==5)].sum()),int((x[idx>=6].argmax(1)==2).sum())])
        print(i,row)
    for i in [12,16,20]:
        print('block',i,np.round(z[4:64:8,3*i+2],2))


if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='fit':
        fit(root)
    else:
        inspect(root)
