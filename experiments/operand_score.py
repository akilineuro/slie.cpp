"""Grade matched changes in role, mention order, wording and irrelevant values."""
from operand_data import *
from roles_score import body_results,history as score_older,difference,counts
from collections import defaultdict
import ast

def numbers(raw):
    try:
        tree=ast.parse('def compute(amount):\n'+raw.decode())
        return {node.value for node in ast.walk(tree) if isinstance(node,ast.Constant) and type(node.value) is int}
    except (SyntaxError,ValueError):
        return set()

def grouped(rows,good,omit):
    groups=defaultdict(list)
    for i,t in enumerate(rows):
        groups[tuple(t[k] for k in ('domain','first','role','wording','reverse','ref') if k not in omit)].append(i)
    expected=144//len(groups)
    assert all(len(g)==expected for g in groups.values())
    return dict(total=len(groups),passed=sum(set(g)<=good for g in groups.values()))

def output(stage,tag):
    folder=root/'rotation' if stage=='rotation' else root
    key='after' if stage=='rotation' else stage
    return read(folder/f'{key}.unseen.{tag}.json')

def panel(tag,stage):
    rows=plan()['test']
    rec=output(stage,tag)
    scores=body_results(rows,rec)
    good=scores['uses_variable']
    matched={k:grouped(rows,good,{k}) for k in ('ref','wording','reverse','role')}
    matched['all']=grouped(rows,good,{'ref','wording','reverse'})
    matched['both_roles']=grouped(rows,good,{'role','ref','wording','reverse'})
    stats={k:len(v) for k,v in scores.items()}
    for key,cond in dict(clean=lambda t:t['ref'] is None,distractor=lambda t:t['ref'] is not None,
            reversed=lambda t:t['reverse'],alternate=lambda t:t['wording'],
            irrelevant_count=lambda t:t['ref'] and t['first']=='scale').items():
        stats[key]=sum(bool(cond(rows[i])) for i in good)
    stats['ref_literal']=sum(t['ref'] is not None and t['ref'] in numbers(bytes.fromhex(r['raw'])) for t,r in zip(rows,rec,strict=True))
    print(tag,stage,stats,matched,flush=True)
    return dict(stats=stats,matched=matched,ids={k:sorted(v) for k,v in scores.items()})

def replay(tag):
    prior_results=read(previous/'scores.json')[tag]
    past=score_older(tag,root=root)
    out={k:difference(set(prior_results['history'][k]['after']),set(v['after'])) for k,v in past.items()}
    for k,rows in {**read(previous/'plan.json'),'control':read(prior/'controls.json')}.items():
        original=prior_results[k] if k!='control' else read(previous/'control.json')[tag]
        v=body_results(rows,read(root/f'after.{k}.{tag}.json'))
        for field in ('answer','uses_variable'):
            out[k+'.'+field]=difference(set(original[field]['after']),v[field])
    return out

def score():
    assert read(root/'plan.json')==plan()
    assert sha256((root/'plan.json').read_bytes()).hexdigest()=='8d4a709443a7f339fa2b68beeb398a18e5396368c68cc91f785e43f1c26c309e'
    audit=read(root/'audit.json')
    for stage,key in [('before','source'),('after','after')]:
        assert sha256(models[stage].read_bytes()).hexdigest()==audit[key]
    report={}
    for tag in headers:
        out=report[tag]={stage:panel(tag,stage) for stage in (*models,'rotation')}
        out['change']={k:difference(set(out['before']['ids'][k]),set(out['after']['ids'][k])) for k in out['before']['ids']}
        out['rotation_change']={k:difference(set(out['before']['ids'][k]),set(out['rotation']['ids'][k])) for k in out['before']['ids']}
        out['train']=sorted(body_results(plan()['train'],read(root/f'after.training.{tag}.json'))['uses_variable'])
        out['history']=replay(tag)
        print(tag,'train',len(out['train']),'test',counts(out['change']['uses_variable']))
        print(tag,'prior', [sum(len(v[field]) for k,v in out['history'].items() if not k.endswith('.uses_variable')) for field in ['before','after','gained','lost']])
    save(root/'scores.json',report)
if __name__=='__main__':
    score()
