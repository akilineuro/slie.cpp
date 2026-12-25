"""Adapter-free Qwen causal replay. Run from the SLIE.cpp root."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from slie_cpp.arithmetic_check import grade
from audit_transfer_retry import grid
from token_traces import vocabulary

BUILD = Path('build-base-debug')
MODEL = Path('models/qwen.gguf')
SPEC = json.loads(Path('runs/distill-01/plan.json').read_text())['specs']['train']
PREFIX = SPEC['direct']['prefix']
SOURCE, TERM = SPEC['direct']['tasks'][16:18]


def rewrite(task, instruction):
    left, _, right = task[-1].split('"""')
    return [*task[:4], '"""'.join((left, instruction, right))]


DONOR = rewrite(SOURCE, 'Return 3 times the sum of books and folders.')


def quote(s):
    return '"'+s.replace('\\','\\\\').replace('"','\\"')+'"'


def replay(queries, prefix=PREFIX, source=SOURCE, donor=DONOR, steps=0, anchor=-1, choices=(220,29242)):
    header = f'{choices[0]} {choices[1]} '+' '.join(map(quote,[prefix,source[-1],donor[-1]]))
    header += f" {steps} {anchor}"
    commands = [f'{site} {head} {scale} '+quote(task[-1]) for site,head,scale,task in queries]
    raw = subprocess.check_output([BUILD/'slie-debug-base',MODEL],
                                  input='\n'.join([header,*commands])+'\n',text=True,timeout=480)
    rows = [line.split() for line in raw.splitlines()]
    pieces = vocabulary(BUILD/'slie',MODEL,{int(t) for row in rows for t in row[2:]})
    results = []
    for (site,head,scale,task),(left,right,*tokens) in zip(
            [(-1,-1,0,source),(-1,-1,0,donor),*queries],rows,strict=True):
        ids = list(map(int,tokens))
        body = b''.join(pieces[t][1] for t in ids if not pieces[t][0])
        expr,sep,_ = body.partition(b'\n')
        mark = grade(expr+sep,*task[:4])
        if grid(task,expr+sep) != {'pass':'pass','wrong':'fail','unsupported':'unknown'}[mark]:
            raise ValueError('verifier disagreement')
        results.append(dict(site=site,head=head,scale=scale,task=task,ids=ids,
                            gap=None if left=="NA" else float(left)-float(right),answer=expr.decode(),mark=mark))
    return results


def scan():
    queries = [(-1,-1,0,SOURCE),(-1,-1,0,DONOR),(-1,-1,0,TERM)]
    queries += [(s,-1,1,SOURCE) for s in range(72)]
    queries += [(s,-1,0,SOURCE) for s in range(72)]
    rows = replay(queries)
    if rows[:2]!=rows[2:4] or any((r['ids'],r['gap'])!=(rows[0]['ids'],rows[0]['gap'])
                                 for r in rows[77:]):
        raise ValueError('capture or zero intervention affected output')
    return rows


def fresh():
    names = [('pens','clips'),('cats','dogs'),('cups','plates'),('keys','locks'),
             ('cars','bikes'),('stars','moons'),('apples','pears'),('chairs','tables')]
    for i,(a,b) in enumerate(names):
        k = [2,4,5,6,7,8,9,2][i]
        for whole,term in [
                (f'Return {b} plus {a}. Multiply the result by {k} after combining them.',
                 f'Return {b} plus {a}. Multiply {a} by {k} before combining them.'),
                (f'Combine {a} and {b} by addition. Scale their total by {k}.',
                 f'Scale {a} by {k}. Add {b} to that product.'),
                (f'Find the sum of {b} and {a}, then multiply it by {k}.',
                 f'Multiply {a} by {k}, then increase it by {b}.')]:
            for op,desc in [(0,whole),(2,term)]:
                yield [op,k,a,b,f'def calculate({a}: int, {b}: int) -> int:\n    """{desc}"""\n    return']


def panel():
    controls = json.loads(Path('runs/distill-01/plan.json').read_text())['specs']['test']['direct']
    return [SOURCE, TERM, *fresh(), *controls['tasks']]


def arms():

    return [('base',-1,-1,{}),('sum',45,8,dict(steps=3,anchor=49,choices=(320,29242))),
              ('term',61,-1,dict(source=TERM,donor=SPEC['restated']['tasks'][17],choices=(6467,29242)))]


def guarded(tasks):
    # Synthetic benchmarks supply the operation independently of the model.
    # Preserve the exact first answer when neither retry can be certified.
    selected = [None]*len(tasks)
    attempts = {}
    for name,site,head,options in arms():
        need = [i for i,r in enumerate(selected) if r is None or r['mark']!='pass']
        attempts[name] = need
        if not need:
            break
        rows = replay([(site,head,1,tasks[i]) for i in need],**options)[2:]
        for i,r in zip(need,rows,strict=True):
            if selected[i] is None or r['mark']=='pass':
                selected[i] = r
    return selected,attempts


def evaluate(out):
    tasks = panel()
    for name,site,head,options in arms():
        rows = replay([(site,head,1,t) for t in tasks],**options)[2:]
        with (out/(name+'.json')).open('x') as f:
            json.dump(rows,f,indent=2)
        print(name,[sum(r['mark']=='pass' for r in subset)
                    for subset in (rows[:2],rows[2:50],rows[50:])],flush=True)


def diagnose(out):
    def save(name, rows):
        with (out/(name+'.json')).open('x') as f:
            json.dump(rows,f,indent=2)
    first = scan()
    save('scan',first)
    config = dict(steps=3,anchor=49,choices=(320,29242))
    paired = replay([(s,-1,1,SOURCE) for s in range(-1,72)],**config)
    save('paired',paired)
    heads = replay([(s,h,1,SOURCE) for s in (42,45) for h in range(14)],**config)
    save('heads',heads)
    save('term',replay([(s,-1,1,TERM) for s in range(37,72,3)],source=TERM,
                       donor=SPEC['restated']['tasks'][17],choices=(6467,29242)))
    if (paired[2]['ids']!=first[5+49]['ids'] or heads[2+14+8]['mark']!='pass' or
            paired[2]['mark']=='pass' or any(r['mark']=='pass' for r in first[5:77])):
        raise RuntimeError('intervention replay mismatch')


def summarize(out):
    banks = [json.loads((out/(name+'.json')).read_text()) for name in ('base','sum','term')]
    selected = []
    for candidates in zip(*banks,strict=True):
        if any(row['task']!=candidates[0]['task'] for row in candidates):
            raise ValueError('task mismatch')
        selected.append(next((r for r in candidates if r['mark']=='pass'),candidates[0]))
    if [r['task'] for r in selected]!=panel():
        raise ValueError('unexpected panel')
    result = {}
    for name,part in [('source',slice(2)),('fresh',slice(2,50)),('controls',slice(50,None))]:
        result[name] = {}
        before = [r['mark']=='pass' for r in banks[0][part]]
        for label,bank in zip(('base','sum','term','verified'),[*banks,selected],strict=True):
            passed = [r['mark']=='pass' for r in bank[part]]
            result[name][label] = dict(correct=sum(passed),
                pairs=sum(x and y for x,y in zip(passed[::2],passed[1::2])),
                gains=sum(y and not x for x,y in zip(before,passed)),
                losses=sum(x and not y for x,y in zip(before,passed)))
    return result,selected


if __name__=='__main__':
    if hashlib.sha256(MODEL.read_bytes()).hexdigest()!='1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32':
        raise ValueError('wrong model')
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=False)
    diagnose(root)
    (root/'eval').mkdir()
    evaluate(root/'eval')
    result,selected = summarize(root/'eval')
    actual,attempts = guarded(panel())
    if actual!=selected:
        raise RuntimeError('guard mismatch')
    (root/'results.json').write_text(json.dumps(dict(summary=result,selected=selected,attempts=attempts),indent=2))
    print(result)
