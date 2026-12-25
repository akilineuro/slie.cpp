"""Offline-only scoring. No generation or model selection here."""
from dataclasses import replace
from five_data import root,prior,read,save,ops,verify,problem,headers,models,sha256
from five_decode import panels
from concept_score import hits
from concept_variable import check
import sys

def matrix(rows,records):
    out=[[0]*6 for _ in ops]
    for t,r in zip(rows,records,strict=True):
        task=problem(t)
        raw=bytes.fromhex(r['raw'])
        predicted=next((j for j,k in enumerate(ops)
                        if verify(replace(task,op=k),raw)=='pass'),5)
        out[ops.index(t['op'])][predicted]+=1
    return out

def score(panel,rows,tag,versions):
    old=read(prior/'followup.json')['panels'] if panel!='test' else {}
    scores={}
    passed={}
    for name in versions:
        folder=root if name=='student' or panel=='test' else prior
        rec=read(folder/f'{name}.{panel}.{tag}.json')
        assert len(rec)==len(rows)
        if panel=='variable':
            cases=read(prior/'variable.json')
            good={i for i,((n,b,op,_),r) in enumerate(zip(cases,rec,strict=True))
                  if check(n,b,op,bytes.fromhex(r['raw']))}
            kinds=[t[2] for t in cases]
        else:
            good=hits(panel,rows,rec)[0]
            kinds=[t.get('group',t.get('skill',t.get('op'))) for t in rows]
        if name!='student' and panel!='test':
            assert old[tag+'.'+panel][name]['ids']==sorted(good)
        size={'test':5,'five':5,'fresh':2,'variable':2}.get(panel)
        full=sum(set(range(i,i+size))<=good for i in range(0,len(rows),size)) if size else None
        groups={s:sum(i in good for i,k in enumerate(kinds) if k==s) for s in sorted(set(kinds))}
        row=dict(correct=len(good),total=len(rows),sets=full,groups=groups,ids=sorted(good))
        for key,before in passed.items():
            row[key]=dict(lost=sorted(before-good),gained=sorted(good-before),kept=len(before&good))
        if panel in ('test','five'):
            row['confusion']=matrix(rows,rec)
            assert sum(v[i] for i,v in enumerate(row['confusion']))==len(good)
        print(tag,panel,name,len(good),full,groups,[len(row[k]['lost']) for k in passed],flush=True)
        passed[name]=good
        scores[name]=row
    return scores

def report():
    assert sha256((root/'plan.json').read_bytes()).hexdigest()=='5f0541459284b6f0a0cecae4773ae412f5a8edabdd759a407d301a596f68a96b'
    data={}
    losses=[]
    for panel,rows in panels().items():
        for tag in headers:
            key=tag+'.'+panel
            s=data[key]=score(panel,rows,tag,models)
            for n in ('base','balanced'):
                lost=s['student'][n]['lost']
                if lost:
                    losses.append([key,n,len(lost)])
    save(root/'scores.json',dict(panels=data,losses=losses,decision='hold' if losses else 'independent review'))

if __name__=='__main__':
    report()
