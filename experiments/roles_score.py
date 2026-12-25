"""Score archived outputs after inference. Never execute a generated function."""
from quantity_roles import *
from steps_score import grade_body,difference,counts,grade,outcome,evaluate,re
from chain_facts import questions
from collections import Counter

def body_results(rows,records):
    scores=[grade_body(t,bytes.fromhex(o['raw'])) for t,o in zip(rows,records,strict=True)]
    return {k:{i for i,v in enumerate(scores) if v[k]} for k in scores[0]}

def matched(rows,good):
    assert len(rows)%9==0
    groups=[set(range(i,i+9)) for i in range(0,len(rows),9)]
    return dict(nine=sum(group<=good for group in groups),
                followups=sum(set(range(i,i+3))<=good for i in range(0,len(rows),3)),
                by_pair=dict(Counter(rows[i]['first']+'-'+rows[i]['second'] for i in good)))

def panel(rows,tag,key):
    results=[body_results(rows,read(root/f'{m}.{key}.{tag}.json')) for m in models]
    a,b=results
    report={k:difference(a[k],b[k]) for k in a}
    report['matched']=[matched(rows,r['uses_variable']) for r in results]
    print(tag,key,{k:counts(report[k]) for k in a},report['matched'][1],flush=True)
    return report

def history(tag,root=root):
    original=read(old/'scores.json')[tag]
    previous=read(old/'plan.json')
    tasks=archive()
    out={}
    for key in historical():
        records=read(root/f'after.{key}.{tag}.json')
        if key.startswith('body.'):
            bank=key[5:]
            results=body_results(previous[bank],records)
            for field in ('answer','uses_variable'):
                out[key+'.'+field]=difference(set(original['body'][bank][field]['after']),results[field])
            continue
        if key.startswith('single_'):
            bank=key[7:]
            a=original['single'][bank]['after']
            b={i for i,(t,r) in enumerate(zip(previous[bank],records,strict=True))
               if evaluate(t,bytes.fromhex(r['raw']))=='pass'}
        else:
            a=original['replay'][key]['after']
            if key=='facts':
                b=set()
                for i,((_,_,answer),r) in enumerate(zip(questions,records,strict=True)):
                    line=bytes.fromhex(r['raw']).decode(errors='replace').split('\n')[0].strip()
                    if re.fullmatch(r'[+-]?[0-9]+',line) and int(line)==answer: b.add(i)
            elif key=='combo':
                b={i for i,(t,r) in enumerate(zip(tasks[key],records,strict=True))
                   if outcome(t,bytes.fromhex(r['raw']))=='pass'}
            else:
                b=grade(key,tasks[key],records)
        out[key]=difference(set(a),b)
    print(tag,'history',{k:counts(v) for k,v in out.items()},flush=True)
    return out

def score():
    assert sha256((root/'plan.json').read_bytes()).hexdigest()=='12a4cc1d0f908f4e9188ce6f1171b5f15f2dd96615a55860f46380bf55d846f3'
    assert read(root/'plan.json')==plan()
    audit=read(root/'audit.json')
    for m,k in [('before','source'),('after','after')]:
        assert sha256(models[m].read_bytes()).hexdigest()==audit[k]
    report={}
    for tag in headers:
        report[tag]={k:panel(rows,tag,k) for k,rows in plan().items()}
        report[tag]['history']=history(tag)
    save(root/'scores.json',report)
if __name__=='__main__':
    score()
