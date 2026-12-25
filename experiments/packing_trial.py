"""One fixed synthetic Qwen repair run. No live request sources or promotion."""
import hashlib,json,sys,time
from pathlib import Path
from slie_cpp.packing_checks import Packing,Permit,admit,verify,NAMES
from bake_heads_eval import generate,read,save

root=Path('runs/packing-01')
base=Path('models/qwen.gguf')
headers={'plain':'','catalog':json.loads((Path(__file__).resolve().parents[1] / "benchmarks/learning/prefixes.json").read_text())["catalog"]}
scope='packing-synthetic'
banks={
 'train':[Packing(n,b,k,j) for n in NAMES[:6] for b in (3,5,8,11,16,24,37,64) for k in ('ceil','pad') for j in (0,1)],
 'replay':[Packing(n,b,k,0) for n in NAMES[:6] for b in (5,11,24,64) for k in ('full','left','scale')],
 'held_out':[Packing(n,b,k,2) for n in NAMES[6:] for b in (7,13,32,55) for k in ('ceil','pad')],
 'retention':[Packing(n,b,k,2) for n in NAMES[6:] for b in (7,13,32,55) for k in ('full','left','scale')]}

def freeze():
    root.mkdir()
    tasks=[t.prompt() for bank in banks.values() for t in bank]
    assert len(set(tasks))==len(tasks)
    save(root/'plan.json',dict(tasks={k:[vars(t) for t in v] for k,v in banks.items()},
        headers={k:hashlib.sha256(h.encode()).hexdigest() for k,h in headers.items()},
        epoch=3,scope=scope))
    for f in ('shapes','weights'):
        (root/f).symlink_to('../head-bake-01/'+f)

def capture():
    for tag,h in headers.items():
        prompts=[t.prompt() for t in banks['train']+banks['replay']]
        for run in ('first','repeat'):
            out=generate(base,h,prompts)
            # Keep only response digests and verdicts on disk.
            if run=='first':
                first=out
        permit=Permit(scope,int(time.time())+3600,True)
        rows=[]
        for i,(t,a,b) in enumerate(zip(banks['train']+banks['replay'],first,out,strict=True)):
            raw,again=bytes.fromhex(a['raw']),bytes.fromhex(b['raw'])
            replay=i>=len(banks['train'])
            item=admit(t,raw,again,permit=permit,scope=scope,replay=replay)
            rows.append(dict(status=verify(t,raw),same=raw==again,accepted=item is not None,
                             digest=hashlib.sha256(raw).hexdigest()))
        save(root/f'{tag}.admission.json',dict(permit=vars(permit),rows=rows))
        print(tag,sum(r['accepted'] for r in rows[:192]),sum(r['accepted'] for r in rows[192:]),flush=True)

if __name__=='__main__':
    freeze()
    capture()
