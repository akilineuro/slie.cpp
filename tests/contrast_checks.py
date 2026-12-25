"""Audit matched schedules, pair isolation, margin signs and rounded updates."""
import json
from pathlib import Path
from retention_trace import tokenize
from contrast_guard import mx,np,prepare,contrast_loss

root=Path('runs/contrast-01')
source=Path('runs/granular-01')
def read(path):
    return json.loads(path.read_text())

def check():
    rows=read(source/'train.json')
    first=len(rows)
    rng=np.random.default_rng(711)
    vocab=np.unique([v for r in rows for v in r['x']+r['y']]+list(range(1000))+list(rng.integers(1000,151936,1800)))
    pairs=prepare(rows,vocab,read(Path("runs/sequence-guard-01/train.json")),tokenize)
    assert json.loads(json.dumps(rows[first:]))==read(root/'pairs.json')
    forbidden={r['text'] for r in read(source/'test.json')+read(root/'fresh.json')}
    assert forbidden.isdisjoint(r['text'] for r in rows)
    ids=np.array([i for bank in pairs.values() for i in bank[0]])
    z=mx.zeros((len(ids),max(len(r['y']) for r in rows),len(vocab)))
    loss=contrast_loss(lambda d,index,c:d,rows,vocab)
    grad=np.asarray(mx.grad(loss)(z,mx.array(ids.astype('int32')),0))
    expected=np.zeros_like(grad)
    for b,i in enumerate(ids):
        for j,token in rows[i]['probes']:
            expected[b,j,np.searchsorted(vocab,token)]=1/len(ids)
            expected[b,j,np.searchsorted(vocab,rows[i]['y'][j])]=-1/len(ids)
    np.testing.assert_array_equal(grad,expected)
    for stage in (4,5):
        steps=read(root/f'contrast{stage}.trace.json')['steps']
        control=read(source/f'example{stage}.trace.json')['steps']
        conflicts=total=rejected=0
        for step,base in zip(steps,control,strict=True):
            assert all(step[k]==base[k] for k in ('epoch','context','old'))
            ids=step['pair_ids']
            assert ids[:2] in sum([pairs[k] for k in ('scope','slice','wrap')],[])
            assert (len(ids)==2 if stage==4 else ids[2:] in pairs['grid'])
            n=len(step['old'])+len(ids)
            before=np.array(step['before']).reshape(12,2,n)[:,:,-len(ids):]
            after=np.array(step['after']).reshape(12,2,n)
            assert np.isfinite(before).all() and (after<=0).all()
            conflicts+=int((before>0).sum())
            total+=before.size
            rejected+=len(step['rejected'])
        assert conflicts>0
        print(stage,len(steps),conflicts,total,rejected)
if __name__=='__main__':
    check()
