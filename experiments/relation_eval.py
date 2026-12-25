"""Generate free first lines. Compute metrics only after recording both versions."""
from relation_capture import GUARD,PREV,Path,json,sys,save,PREFIX,MODEL,subprocess
from wording_compare import Engine,generate,stage,diff


def read(path):
    return json.loads(path.read_text())


def run(root,bank,tag):
    path=root/bank
    prompts=read(path/'prompts.json')
    label='v3.' if bank=='blind' else ''
    routes=read(path/f'{tag}.{label}routes.json')
    assert len(routes)==len(prompts)
    prefix=PREFIX if tag=='prefix' else ''
    with Engine(MODEL,backend='metal',kv_format='int4',public_prefix=prefix,slots=3072,concurrency=8) as e:
        candidate=[None]*len(prompts)
        for k in ['guarded','whole','single']:
            slot=stage(e,GUARD if k=='guarded' else root/k)
            if k=='guarded':
                baseline=generate(e,prefix,prompts,[slot]*len(prompts))
            idx=[i for i,r in enumerate(routes) if r['version']==k]
            rows=generate(e,prefix,[prompts[i] for i in idx],[slot]*len(idx))
            for i,row in zip(idx,rows,strict=True):
                candidate[i]=row
            assert e._retire(slot)
    if bank=='other':
        assert baseline==candidate
        save(path/'other.json',candidate)
        print('unrelated',len(candidate),'unchanged',flush=True)
        return
    if bank in ['transfer','blind']:
        tasks=read(root/f'{bank}.json')
    elif bank in ('fresh','replay'):
        tasks=[r['task'] for r in read(GUARD/f'replay/{bank}.{tag}.json')]
    else:
        tasks=read(PREV/bank/'plan.json')['tasks']
    assert [t[-1] for t in tasks]==prompts
    for rows,v in [(baseline,'previous'),(candidate,'routed')]:
        for r,t in zip(rows,tasks,strict=True):
            r['task']=t
        save(path/(tag+'.'+(label if v=='routed' else '')+v+'.json'),rows)
    result=diff(baseline,candidate)
    save(path/f'{tag}.{label}scores.json',result)
    print(bank,tag,result,flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1])
    for bank in sys.argv[2:]:
        for tag in (['plain'] if bank=='other' else ['prefix'] if bank=='replay' else ['plain','prefix']):
            run(root,bank,tag)
