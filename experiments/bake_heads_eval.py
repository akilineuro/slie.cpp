"""Clean checkpoint reload. Only public Engine.submit is used, with no version handles."""
from pathlib import Path
import json,sys
from slie_cpp import Engine


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2)


def generate(model,header,prompts,*,lines=1):
    if lines not in (1,2,3):
        raise ValueError("expected one to three lines")
    out=[dict(ids=[],raw='') for _ in prompts]
    with Engine(model,backend='metal',kv_format='int4',public_prefix=header,slots=3072,concurrency=8) as engine:
        for low in range(0,len(prompts),8):
            queue={engine.submit(header+p,32):low+j for j,p in enumerate(prompts[low:low+8])}
            for _ in range(256):
                if not queue:
                    break
                for ev in engine.tick():
                    r=out[queue[ev.id]]
                    if ev.generated!=len(r['ids'])+1:
                        raise RuntimeError('generation order')
                    r['ids'].append(ev.token)
                    r['raw']+=ev.piece.hex()
                    if ev.finish or (b'\n' in ev.piece and bytes.fromhex(r['raw']).count(b'\n')>=lines):
                        if not ev.finish and not engine.cancel(ev.id):
                            raise RuntimeError('cancel')
                        del queue[ev.id]
            if queue:
                raise RuntimeError('stalled')
    return out


def run(root,name,bank,tags):
    model=Path('models/qwen.gguf') if name=='base' else root/(name+'.gguf')
    headers=read(Path('runs/head-quantity-01/holdout/headers.json'))
    out=root/bank
    out.mkdir(exist_ok=True)
    if bank=='dev':
        tasks=read(Path('runs/head-quantity-01/holdout/tasks.json'))
        tasks+=read(Path('runs/relations-01/unseen/plain.v3.routed.json'))[60:62]
        tasks=[x['task'] if isinstance(x,dict) else x for x in tasks]
        tasks+=[x['task'] for x in read(Path('runs/context-01/paired/replay/prefix.base.json'))[:2]]
    elif bank=='replay':
        tasks=[x['task'] for x in read(Path('runs/context-01/paired/replay/prefix.base.json'))]
    elif bank=='other':
        tasks=[[None,p] for p in read(Path('runs/relations-01/other/prompts.json'))]
    else:
        tasks=read(root/(bank+'.json'))
    for tag in tags:
        rows=generate(model,headers[tag],[t[-1] for t in tasks])
        for task,row in zip(tasks,rows,strict=True):
            row['task']=task
        save(out/f'{tag}.{name}.json',rows)
        print(name,bank,tag,len(rows),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],sys.argv[4:])
