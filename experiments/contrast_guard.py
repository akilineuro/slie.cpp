"""Training-only pairs. Protect the first decision separating two expressions."""
import numpy as np
import mlx.core as mx

def prepare(rows,vocab,prior,tokenize):
    allowed=set(vocab.tolist())
    sizes=sorted({r['target'].split()[-1] for r in prior if r['skill']=='wrap'})
    literal={n:ids[0] for n,ids in zip(sizes,tokenize([' '+n for n in sizes]),strict=True)}
    pairs={}
    # Keep the original sampled output head and optimizer batches unchanged.
    for skill in ('scope','wrap','slice','grid'):
        bank=[r for r in (rows if skill=='grid' else prior) if r['skill']==skill]
        pairs[skill]=[]
        for a,b in zip(bank[::2],bank[1::2],strict=True):
            assert a['text'].splitlines()[0]==b['text'].splitlines()[0]
            if not set(a['y']+b['y'])<=allowed:
                continue
            j=next(i for i,(x,y) in enumerate(zip(a['y'],b['y'])) if x!=y)
            pair=[]
            for good,bad in ((a,b),(b,a)):
                # On cycles protect both the sign and the variable versus a
                # literal ring size. Derive the competing token from this tokenizer.
                probes=[(j,bad['y'][j])]
                if skill=='wrap':
                    token=literal[good['target'].split()[-1]]
                    assert token in allowed and good['y'][j+1]!=token
                    probes.append((j+1,token))
                pair.append(len(rows))
                rows.append(dict(good,probes=probes))
            pairs[skill].append(pair)
        assert pairs[skill],skill
    return pairs

def contrast_loss(logits,rows,vocab):
    table=[]
    for row in rows:
        probes=row.get('probes',[])
        table.append([(j,np.searchsorted(vocab,row['y'][j]),np.searchsorted(vocab,b))
                      for j,b in probes]+[(0,0,0)]*(2-len(probes)))
    table=mx.array(np.asarray(table,dtype=np.int32))
    def loss(d,index,c):
        z=logits(d,index,c)
        probe=table[index]
        batch=mx.arange(len(index))[:,None]
        right=z[batch,probe[:,:,0],probe[:,:,1]]
        wrong=z[batch,probe[:,:,0],probe[:,:,2]]
        return (wrong-right).sum()/len(index)
    return loss

def sample(pairs,stage,step,rng):
    skills=['scope','wrap','slice']
    selected=[skills[step%len(skills)]]
    if stage==5:
        selected.append('grid')
    return [i for s in selected for i in pairs[s][rng.integers(len(pairs[s]))]]
