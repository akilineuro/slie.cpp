"""Train offline, then reload standalone GGUFs and record unassisted first lines."""
from debug_base import BUILD, MODEL, SPEC, SOURCE, TERM, PREFIX, DONOR, quote, panel, grade, grid
from precision_transfer import collect
from slie_cpp import Engine
from pathlib import Path
import json
import sys
import subprocess
import hashlib

CLI = BUILD/'slie-fit-activation'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    with path.open('x') as f:
        json.dump(value,f,indent=2)


def capture(root):
    examples = [(SOURCE[-1],' 3 *',1),(DONOR[-1],' 3 *',0)]
    for bank in SPEC.values():
        for op,k,a,b,p in bank['tasks']:
            tail = f' {k} * (' + a + (' + ' if op%2==0 else ' - ') + b + ')'
            examples.append((p,tail,int(op%2==0)))
    # Negative examples cover other prompt positions and common unrelated returns.
    for _,_,_,_,p in SPEC['direct']['tasks'][::3]:
        for cut in (5,12,21,32,45,56,len(p)-8,len(p)-15):
            examples.append((p[:cut],'',0))
    for a,b in [('x','y'),('books','folders'),('count','size'),('elm','pine')]:
        for word,sign in [('product','*'),('difference','-'),('sum','+'),('ratio','/')]:
            p=f'def calculate({a}: int, {b}: int) -> int:\n    """Return the {word} of {a} and {b}."""\n    return'
            examples.append((p,f' {a} {sign} {b}',0))
    save(root/'examples.json',examples)
    data = quote(PREFIX)+'\n'+'\n'.join(quote(p)+' '+quote(t) for p,t,_ in examples)
    with (root/'states.bin').open('xb') as f:
        subprocess.run([CLI,MODEL],input=data,text=True,stdout=f,check=True,timeout=300)


def export(root,name):
    factors=root/(name+'.bin')
    artifact=root/(name+'.gguf')
    sha=subprocess.check_output([CLI,MODEL,factors,artifact],text=True).strip()
    if sha!=digest(artifact):
        raise ValueError('export hash')
    save(root/(name+'.manifest.json'),dict(base=digest(MODEL),factors=digest(factors),gguf=sha))


def generate(model,tasks):
    with Engine(model,backend='metal',slots=3072,concurrency=8,public_prefix=PREFIX,kv_format='int4') as engine:
        rows=collect(engine,0,dict(tasks=tasks,prefix=PREFIX))
    return [dict(task=t,ids=[step[0] for step in row],
                 raw=b''.join(bytes.fromhex(step[1]) for step in row).hex())
            for t,row in zip(tasks,rows,strict=True)]


def mark(r):
    expr,sep,_=bytes.fromhex(r['raw']).partition(b'\n')
    t=r['task']
    verdict=grade(expr+sep,*t[:4])
    if (grid(t,expr+sep)=='pass')!=(verdict=='pass'):
        raise ValueError('checker disagreement')
    return verdict=='pass'


def dev(root,name):
    model=MODEL if name=='base' else root/(name+'.gguf')
    tasks=[SOURCE,TERM,*SPEC['direct']['tasks'][:16],*SPEC['restated']['tasks'][:16]]
    rows=generate(model,tasks)
    save(root/(name+'.dev.json'),rows)
    print(name,sum(map(mark,rows)),[bytes.fromhex(r['raw']).strip() for r in rows[:2]],flush=True)


if __name__=='__main__':
    root=Path(sys.argv[1])
    if digest(MODEL)!='1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32':
        raise ValueError('base model')
    if sys.argv[2]=='capture':
        capture(root)
    else:
        for name in sys.argv[2:]:
            if name!='base':
                export(root,name)
            dev(root,name)
