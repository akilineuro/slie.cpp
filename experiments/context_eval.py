"""Evaluate activation-conditioned weights without using a verifier during decoding."""
import json
import sys
from pathlib import Path
from bake_activation import MODEL,PREFIX,SOURCE,TERM,Engine,save
from test_baked_model import diff
from slie_cpp.context_update import stage_context


def stage(engine,root,mode='context'):
    if mode=='context':
        return stage_context(engine,root)
    config=json.loads((root/'gate.json').read_text())
    bounds=None if mode=='always' else mode
    return engine._stage(root/'weights.slie',config['adapter'],config['parent'],
                         final_down=True,minimum=bounds)


def generate(engine,prefix,prompts,versions):
    if len(prompts)!=len(versions):
        raise ValueError('version count')
    rows=[dict(ids=[],raw='') for _ in prompts]
    for start in range(0,len(prompts),8):
        pending={engine._submit(versions[i],prefix+prompts[i],32):i
                 for i in range(start,min(start+8,len(prompts)))}
        for _ in range(256):
            if not pending:
                break
            for event in engine.tick():
                r=rows[pending[event.id]]
                if event.generated!=len(r['ids'])+1 or event.cached_tokens!=(2048 if prefix else 0):
                    raise RuntimeError('generation order or cache mismatch')
                r['raw']+=event.piece.hex()
                r['ids'].append(event.token)
                if event.finish or b'\n' in event.piece:
                    if not event.finish and not engine.cancel(event.id):
                        raise RuntimeError('cancel failed')
                    del pending[event.id]
        if pending:
            raise RuntimeError('generation stalled')
    return rows


def run(root,out,tasks,groups,contexts=('plain','prefix'),modes=('base','always','context')):
    out.mkdir(exist_ok=False)
    save(out/'plan.json',dict(tasks=tasks,groups=groups,policy=json.loads((root/'gate.json').read_text())))
    for tag in contexts:
        prefix=PREFIX if tag=='prefix' else ''
        with Engine(MODEL,backend='metal',slots=3072,concurrency=8,public_prefix=prefix,kv_format='int4') as e:
            for mode in modes:
                v=0 if mode=='base' else stage(e,root,mode)
                rows=generate(e,prefix,[t[-1] for t in tasks],[v]*len(tasks))
                if v and not e._retire(v):
                    raise RuntimeError('retirement failed')
                for t,r in zip(tasks,rows,strict=True):
                    r['task']=t
                save(out/f'{tag}.{mode}.json',rows)
                if mode=='base':
                    base=rows
                    continue
                scores={k:diff(*[[r[i] for i in indices] for r in (base,rows)]) for k,indices in groups.items()}
                save(out/f'{tag}.{mode}.scores.json',scores)
                print(tag,mode,[(k,s['base'],s['candidate'],len(s['gains']),len(s['losses'])) for k,s in scores.items()],flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1])
    dev=json.loads(Path('runs/features-01/plan.json').read_text())
    run(root,root/'dev',dev['tasks'],dev['groups'])
