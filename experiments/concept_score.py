"""Score after native decoding. Generated expressions never run as Python."""
from dataclasses import replace
from concept_data import root,Path,read,save,problem,verify,models,headers,old
from reuse_score import flag
import hashlib

def hits(panel,tasks,records):
    scores=set()
    alternate=[]
    unknown=[]
    for i,(t,r) in enumerate(zip(tasks,records,strict=True)):
        if panel=='earlier':
            if flag(t,r):
                scores.add(i)
            continue
        task=problem(t)
        raw=bytes.fromhex(r['raw'])
        verdict=verify(task,raw)
        if verdict=='pass':
            scores.add(i)
        elif verdict=='unknown':
            unknown.append(i)
        elif panel=='fresh':
            opposite='pad' if task.op=='ceil' else 'ceil'
            if verify(replace(task,op=opposite),raw)=='pass':
                alternate.append(i)
    return scores,alternate,unknown

def score(panel,tag,tasks):
    result={}
    groups={'all':set(range(len(tasks)))}
    if panel=='legacy':
        for group in ('repair','retention','held_out'):
            groups[group]={i for i,t in enumerate(tasks) if t['group']==group}
    types=[t['skill' if panel=='earlier' else 'op'] for t in tasks]
    for kind in sorted(set(types)):
        groups[kind]={i for i,s in enumerate(types) if s==kind}
    successes={}
    for name in models:
        records=read(root/f'{name}.{panel}.{tag}.json')
        good,alt,unknown=hits(panel,tasks,records)
        successes[name]=good
        entry=dict(passes=sorted(good),opposite=alt,unknown=unknown,groups={})
        if panel=='fresh':
            entry['both']=sum({i,i+1}<=good for i in range(0,len(tasks),2))
        for label,ids in groups.items():
            entry['groups'][label]=dict(n=len(ids),correct=len(good&ids))
            for baseline,b in successes.items():
                if baseline!=name:
                    entry['groups'][label][baseline]=dict(kept=len(good&b&ids),
                        lost=sorted((b-good)&ids),gained=sorted((good-b)&ids))
        result[name]=entry
        print(panel,tag,name,len(good),entry.get('both',''),len(alt),
              {k:v['correct'] for k,v in entry['groups'].items() if k!='all'},
              {k:len(v['lost']) for k,v in entry['groups']['all'].items() if isinstance(v,dict)},flush=True)
    if panel=='earlier':
        archive=read(old/'earlier.json')[tag]
        counts=result['previous']['groups']['all']['base']
        assert counts['lost']==archive['lost'] and counts['gained']==archive['gained']
    if panel=='legacy':
        archive=read(old/'audit.json')['results'][tag]
        for name,ref in [('base','parent'),('previous','candidate')]:
            for group in ('repair','retention','held_out'):
                assert result[name]['groups'][group]['correct']==archive[group][ref]
    return result

if __name__=='__main__':
    assert hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()=='9e5a3030927e14fbf2460d8380ef5e0be8a3901f1a1bd6e168ee48dbf570e355'
    panels={'fresh':read(root/'plan.json')['fresh'],'earlier':read(Path('runs/granular-01/test.json')),
            'legacy':read(root/'legacy.json')}
    scores={p+'.'+tag:score(p,tag,tasks) for p,tasks in panels.items() for tag in headers}
    losses=[(panel,name) for panel,s in scores.items() for name in ('base','previous')
            if s['principle']['groups']['all'][name]['lost']]
    save(root/'scores.json',dict(panels=scores,losses=losses,decision='hold' if losses else 'independent review'))
