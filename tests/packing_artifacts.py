"""Check every training token and persisted observation against its limited schema."""
import re
import json
from packing_trial import root,banks,headers,read,save,verify
from retention_trace import tokenize

def audit():
    baseline=read(root/'plan.json')
    assert baseline['tasks']=={name:[vars(t) for t in bank] for name,bank in banks.items()}
    observations=[]
    for tag in headers:
        data=read(root/f'{tag}.admission.json')
        assert set(data)=={'permit','rows'}
        assert set(data['permit'])=={'scope','consent','expires'}
        observations.append(data['rows'])
        for name in ['parent','candidate','admission']:
            records=data['rows'] if name=='admission' else read(root/f'{name}.{tag}.json')
            for r in records:
                assert set(r)==({'status','digest','accepted','same'} if name=='admission' else {'status','digest'})
                assert r['status'] in {'pass','fail','unknown'}
                assert re.fullmatch('[0-9a-f]{64}',r['digest'])
    items=[]
    for i,(task,a,b) in enumerate(zip(banks['train']+banks['replay'],*observations,strict=True)):
        replay=i>=len(banks['train'])
        for r in (a,b):
            assert r['accepted']==(r['same'] and r['status']==('pass' if replay else 'fail'))
        if a['accepted'] and b['accepted']:
            items.append((task,replay))
    data=read(root/'data.json')
    assert set(data)=={'prefix','rows'} and data['prefix']==tokenize([headers['catalog']])[0]
    x=tokenize([t.prompt() for t,_ in items])
    y=tokenize([t.correction() for t,_ in items])
    for row,p,q,(task,replay) in zip(data['rows'],x,y,items,strict=True):
        assert row==dict(x=p,y=q,w=.5 if replay else 1.)
        assert verify(task,task.correction().encode())=='pass'
    print(len(items),'training rows matched canonical tokens and all response schemas passed')
    audit=read(root/'audit.json')
    older=read(root/'earlier.json')
    reasons=list(audit['flags'])
    for tag in headers:
        if older[tag]['lost']:
            reasons.append([tag,'earlier','loss'])
    save(root/'review.json',dict(decision='hold' if reasons else 'independent review required',
                                 reasons=reasons,rows=len(items),candidate=audit['candidate']))

if __name__=='__main__':
    audit()
