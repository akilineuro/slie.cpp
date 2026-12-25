"""Score saved first responses. Never call the generator during grading."""
from dataclasses import replace
from collections import Counter
from meaning_data import root,parent,headers,read,save,ops,problem,verify,sha256,historical,models
from five_data import prior
from concept_score import hits
from concept_variable import check


def diagnose(rows,records):
    # Each cell holds all five operations, two capacities and three reference settings.
    outcomes={}
    wrong=Counter()
    for t,r in zip(rows,records,strict=True):
        a=problem(t)
        raw=bytes.fromhex(r['raw'])
        key=(t['block'],t['ref'],t['op'])
        verdict=verify(a,raw)
        if verdict=='pass':
            outcomes[len(outcomes)]=True
            continue
        outcomes[len(outcomes)]=False
        if verdict=='unknown':
            wrong['unsupported']+=1
        elif any(verify(replace(a,op=k),raw)=='pass' for k in ops if k!=key[2]):
            wrong['different_operation']+=1
        elif t['ref'] and verify(replace(a,block=t['ref']),raw)=='pass':
            wrong['reference_as_capacity']+=1
        else:
            wrong['other']+=1
    def allpass(indices):
        return all(outcomes[i] for i in indices)
    groups=range(0,len(rows),30)
    return dict(errors=dict(wrong),
                by_op={op:sum(outcomes[i] for i,t in enumerate(rows) if t['op']==op) for op in ops},
                by_ref={str(ref):sum(outcomes[i] for i,t in enumerate(rows) if t['ref']==ref) for ref in (0,39,84)},
                all_five=sum(allpass(range(i,i+5)) for i in range(0,len(rows),5)),
                both_capacities=sum(allpass([i,i+5]) for i in range(len(rows)) if i%10<5),
                all_refs=sum(allpass([i,i+10,i+20]) for i in range(len(rows)) if i%30<10),
                all_six=sum(allpass([g+j+5*k for k in range(6)]) for g in groups for j in range(5)))

def score(panel,rows,tag):
    report={}
    passed={}
    for name in models:
        if panel=='new' or name=='candidate':
            file=root/f'{name}.{panel}.{tag}.json'
        elif name=='parent':
            file=parent/f'student.{panel}.{tag}.json'
        else:
            file=(parent if panel=='test' else prior)/f'base.{panel}.{tag}.json'
        records=read(file)
        assert len(records)==len(rows)
        if panel=='variable':
            cases=read(prior/'variable.json')
            correct={i for i,((n,b,op,_),r) in enumerate(zip(cases,records,strict=True))
                     if check(n,b,op,bytes.fromhex(r['raw']))}
        else:
            correct=hits(panel,rows,records)[0]
        if panel!='new' and name!='candidate':
            before=read(parent/'scores.json')['panels'][tag+'.'+panel]
            assert sorted(correct)==before['student' if name=='parent' else name]['ids']
        current=dict(n=len(records),correct=len(correct),ids=sorted(correct))
        if panel=='new':
            current.update(diagnose(rows,records))
            assert sum(current['errors'].values())+len(correct)==len(rows)
        for k,v in passed.items():
            current[k]=dict(lost=sorted(v-correct),kept=len(v&correct),gains=sorted(correct-v))
        passed[name]=correct
        report[name]=current
        print(tag,panel,name,len(correct),[len(current[k]['lost']) for k in passed if k!=name],
              current.get('by_op',''),current.get('all_six',''),flush=True)
    return report

if __name__=='__main__':
    plan=root/'plan.json'
    assert sha256(plan.read_bytes()).hexdigest()=='6a265c80e9aaed020d3547ca6627aec407b87196560531628242e3a774b734e0'
    panels={'new':read(plan)['test'],**historical()}
    scores={tag+'.'+p:score(p,tasks,tag) for p,tasks in panels.items() for tag in headers}
    losses=[k for k,v in scores.items() if v['candidate']['parent']['lost'] or v['candidate']['base']['lost']]
    save(root/'scores.json',dict(panels=scores,losses=losses,decision='hold' if losses else 'review'))
