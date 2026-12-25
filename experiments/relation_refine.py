"""Refine the router using extra near-miss training contrasts."""
from relation_route import Path,sys,read,traces,np,json,SITES

VIEWS=SITES+[43,49]


def features(root,bank,tag):
    x=traces(root/bank,tag)[:,VIEWS].astype(float)
    return x/np.linalg.norm(x,axis=2,keepdims=True)


def fit(root):
    y=np.array(read(root/'labels.json')+read(root/'extra.json'))
    domain=np.r_[np.arange(224)%14<8,np.arange(120)%10<6]
    y[~domain]=0
    labels=np.vstack([y==1,y==-1,y==0]).T.astype(float)
    weights=[]
    for tag in ['plain','prefix']:
        t=np.concatenate([features(root,bank,tag) for bank in ['train','extra']])
        weights.append(t)
    xs=np.vstack(weights)
    w=[]
    for j in range(len(VIEWS)):
        x=np.column_stack([xs[:,j],np.ones(len(xs))])
        g=x@x.T
        w.append(x.T@np.linalg.solve(g+.003*np.eye(len(g)),np.tile(labels,(2,1))))
    np.savez(root/'router.npz',weights=w,refs=weights,labels=y,sites=VIEWS)


def choose(model,x,tag,strict=True):
    floor=float(model["prefix_floor"]) if tag=="prefix" and "prefix_floor" in model else .52
    t=model['refs'][int(tag=='prefix')]
    z=np.einsum('bsh,shc->bsc',x,model['weights'][:,:-1])+model['weights'][:,-1]
    d=(x.reshape(len(x),-1)@t.reshape(len(t),-1).T)/len(VIEWS)
    rows=[]
    for score,similarity in zip(z,d):
        near=model['labels'][np.argsort(-similarity)[:5]]
        mean=score.mean(0)
        j=int(np.argmax(mean))
        choice='guarded'
        if (j<2 and mean[j]>floor and mean[j]-mean[1-j]>.22 and similarity.max()>.86
                and (near!=0).sum()>=4 and (near==(1 if j==0 else -1)).sum()>=2
                and (score.argmax(1)==j).sum()>=3):
            choice=['whole','single'][j]
        if strict and (near[0]!=(1 if j==0 else -1) or (near==near[0]).sum()<3):
            choice='guarded'
        rows.append(dict(version=choice,score=mean.tolist(),nearest=near.tolist(),similarity=float(similarity.max())))
    return rows


def plan(root,bank,version='v3'):
    for tag in (['plain'] if bank=='other' else ['prefix'] if bank=='replay' else ['plain','prefix']):
        with np.load(root/'router.npz') as model:
            routes=choose(model,features(root,bank,tag),tag,version!='v2')
        with (root/bank/f'{tag}.{version}.routes.json').open('x') as f:
            json.dump(routes,f,indent=2)
        print(bank,tag,sum(r['version']!='guarded' for r in routes))


if __name__=='__main__':
    root=Path(sys.argv[1])
    if not (root/'router.npz').exists():
        fit(root)
    for name in sys.argv[3:]:
        plan(root,name,sys.argv[2])
