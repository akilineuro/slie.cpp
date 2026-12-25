"""Frozen model evaluation. Never pass operation labels to inference."""
from bake_activation import MODEL, panel, digest, generate, mark, save
from precision_bank import tasks as slices
from slie_cpp.slice_checks import verify
from pathlib import Path
import json
import sys


def new_pairs():
    for k,a,b in [(2,'bowls','trays'),(3,'socks','caps'),(4,'tiles','bricks'),(5,'hats','coats'),
                  (6,'mugs','jars'),(7,'tops','skirts'),(8,'vans','trucks'),(9,'trees','shrubs')]:
        for op,description in [
                (0,f'Return {b} plus {a}. Multiply the result by {k} after combining them.'),
                (2,f'Return {b} plus {a}. Multiply {a} by {k} before combining them.'),
                (0,f'There are {k} rooms. Each holds {a} and {b}. Return the total object count across rooms.'),
                (2,f'There are {k} rooms holding {a} each. Include {b} extra objects once. Return the total count.')]:
            yield [op,k,a,b,f'def calculate({a}: int, {b}: int) -> int:\n    """{description}"""\n    return']


def simple():
    for a,b in [('x','y'),('red','blue'),('cost','tax'),('wins','ties'),('north','south'),('a','b')]:
        for op,description in [(0,f'Add {a} and {b}.'),(1,f'Subtract {b} from {a}.')]:
            yield [op,1,a,b,f'def calculate({a}: int, {b}: int) -> int:\n    """{description}"""\n    return']


def check(r):
    mode,k,a,b,_=r['task']
    if isinstance(mode,int):
        return mark(r)
    def oracle(n,m):
        indices=tuple(range(n))
        return dict(head=indices[:m],tail=indices[n-m:],drop=indices[m:],clip=indices[:n-m])[mode][::k]
    return verify(a,b,bytes.fromhex(r['raw']),oracle).status=='pass'


def diff(before,after):
    if [r['task'] for r in before]!=[r['task'] for r in after]:
        raise ValueError('mismatched tasks')
    x,y=list(map(check,before)),list(map(check,after))
    return dict(n=len(x),base=sum(x),candidate=sum(y),
                gains=[i for i in range(len(x)) if y[i] and not x[i]],
                losses=[i for i in range(len(x)) if x[i] and not y[i]],
                changed=sum(a['ids']!=b['ids'] for a,b in zip(before,after)),
                pairs=[sum(a and b for a,b in zip(z[::2],z[1::2])) for z in (x,y)])


def run(root,names):
    groups={'original':panel()[:2],'previous48':panel()[2:50],'archived':panel()[50:],
            'new':list(new_pairs()),'simple':list(simple()),'slices':list(slices())}
    tasks=sum(groups.values(),[])
    training={p for p,_,_ in json.loads((root/'examples.json').read_text())}
    if any(t[-1] in training for t in tasks[2:]) or len({t[-1] for t in tasks})!=len(tasks):
        raise ValueError('overlap')
    for name in names:
        model=MODEL if name=='base' else root/(name+'.gguf')
        if name!='base' and digest(model)!=json.loads((root/(name+'.manifest.json')).read_text())['gguf']:
            raise ValueError('unrecognized weights')
        rows=generate(model,tasks)
        save(root/(name+'.test.json'),rows)
        original=json.loads((root/'base.test.json').read_text())
        results={}
        i=0
        for group,examples in groups.items():
            end=i+len(examples)
            results[group]=diff(original[i:end],rows[i:end])
            i=end
        save(root/(name+'.scores.json'),results)
        print(name,results,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2:])
