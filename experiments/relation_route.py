"""Route from prompt-only activations with distance-based abstention."""
from relation_probe import scores,traces,read,Path,np,json,sys

SITES=[33,36,46]


def features(root,name,tag):
    x=traces(root/name,tag)[:,SITES]
    return x/np.linalg.norm(x,axis=2,keepdims=True)


def infer(root,name,tag):
    z=scores(root,name,tag)[:,SITES]
    x=features(root,name,tag)
    t=features(root,'train',tag)
    d=((x.reshape(len(x),-1)@t.reshape(len(t),-1).T)/len(SITES))
    idx=np.argsort(-d,axis=1)[:,:5]
    return z.mean(1),d.max(1),idx%14


if __name__=='__main__':
    root=Path(sys.argv[1])
    for name in ['other','fresh','replay','check','unseen']:
        z,d,idx=infer(root,name,'prefix' if name=='replay' else 'plain')
        print(name,np.round(np.percentile(d,[0,50,90,100]),3))
        for i in (range(8) if name!='unseen' else [*range(8),60,61]):
            print(i,round(d[i],4),idx[i],np.round(z[i],2))


def route(root,name,tag):
    z,d,idx=infer(root,name,tag)
    rows=[]
    for score,dist,near in zip(z,d,idx):
        choice=int(np.argmax(score))
        selected='guarded'
        if (dist>=.86 and (near<8).sum()>=4 and near[0]<8 and choice!=2
                and score[choice]>=.45 and score[choice]-score[1-choice]>.13
                and (near%2==choice).sum()>=2):
            selected=['whole','single'][choice]
        rows.append(dict(version=selected,score=score.tolist(),similarity=float(dist),neighbors=near.tolist()))
    return rows
