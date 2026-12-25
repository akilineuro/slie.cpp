"""First-answer comparisons. No operation labels are supplied to the engine."""
from context_eval import MODEL,PREFIX,Engine,generate,stage,save,diff
from pathlib import Path
import sys
import json

PAIR=Path('runs/context-01/paired')


def evaluate(out,tasks,groups,versions,tags=('plain','prefix')):
    out.mkdir(exist_ok=False)
    save(out/'plan.json',dict(tasks=tasks,groups=groups,versions={name:json.loads((folder/'gate.json').read_text())
              if folder else None for name,folder in versions.items()}))
    for tag in tags:
        prefix=PREFIX if tag=='prefix' else ''
        with Engine(MODEL,backend='metal',slots=3072,concurrency=8,public_prefix=prefix,kv_format='int4') as engine:
            for name,folder in versions.items():
                version=stage(engine,folder) if folder else 0
                rows=generate(engine,prefix,[t[-1] for t in tasks],[version]*len(tasks))
                if version and not engine._retire(version):
                    raise RuntimeError('retire')
                for row,task in zip(rows,tasks,strict=True):
                    row['task']=task
                save(out/f'{tag}.{name}.json',rows)
                if name=='prior':
                    prior=rows
                    continue
                scores={k:diff(*[[r[i] for i in indices] for r in [prior,rows]]) for k,indices in groups.items()}
                save(out/f'{tag}.{name}.scores.json',scores)
                print(tag,name,[(k,v['base'],v['candidate'],len(v['gains']),len(v['losses'])) for k,v in scores.items()],flush=True)


def develop(root):
    plan=json.loads((PAIR/'fresh/plan.json').read_text())
    tasks=[t for i,t in enumerate(plan['tasks']) if i>=96 or (i<64 and i%8 in (2,3))]
    evaluate(root/'development',tasks,dict(reworded=list(range(16)),books=[16,17]),
             dict(prior=PAIR,both=root/'both',factor=root/'factor',group=root/'group'))


if __name__=='__main__':
    develop(Path(sys.argv[1]))
