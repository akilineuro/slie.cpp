"""Replay the previous router, regenerating every request routed to the modified weights."""
from relation_eval import read,Path,Engine,MODEL,stage,generate,diff,PREFIX,save,sys
from test_baked_model import check

OLD=Path('runs/relations-01')


def evaluate(root,tag):
    prefix=PREFIX if tag=='prefix' else ''
    trials=[]
    for bank in ['unseen','check','final','transfer','blind','fresh','replay']:
        if bank=='replay' and not prefix:
            continue
        folder=OLD/bank
        prior=read(folder/f'{tag}.v3.routed.json')
        routes=read(folder/f'{tag}.v3.routes.json')
        for i,(row,r) in enumerate(zip(prior,routes,strict=True)):
            if r['version']=='single':
                trials.append((bank,i,row))
    with Engine(MODEL,backend='metal',kv_format='int4',public_prefix=prefix,slots=3072,concurrency=8) as e:
        v=stage(e,root/'single')
        rows=generate(e,prefix,[t[2]['task'][-1] for t in trials],[v]*len(trials))
    records=[]
    for (bank,i,prev),row in zip(trials,rows,strict=True):
        row['task']=prev['task']
        records.append(dict(bank=bank,index=i,previous=prev,current=row))
    save(root/f'{tag}.replay.json',records)
    print(tag,diff([r[2] for r in trials],rows),flush=True)
    for r in records:
        a,b=r['previous'],r['current']
        if a!=b or (r['bank']=='unseen' and r['index']==61):
            print(r['bank'],r['index'],check(a),check(b),bytes.fromhex(a['raw']),bytes.fromhex(b['raw']),flush=True)


if __name__=='__main__':
    for tag in ['prefix','plain']:
        evaluate(Path(sys.argv[1]),tag)
