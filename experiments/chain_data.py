"""Freeze ordered pairs and vocabulary before training. Runtime gets text only."""
from recovery_data import root as prev, headers, read, save, Path, sha256, panels, generate
from recovery_parts import parts
import sys
root=Path('runs/chain-01')
models={'before':prev/'repair.gguf','after':root/'chain.gguf'}
ops=('full','left','scale')
sign=dict(full='//',left='%',scale='*')
held={('full','left'),('left','scale'),('scale','full')}

def plan():
    out={'train':[],'pairs':[],'transfer':[]}
    for split,rows in out.items():
        train=split=='train'
        capacities=[(11,3),(14,6),(17,5),(23,7),(19,4),(26,9)] if train else [(13,4),(16,7),(21,5),(28,6)]
        for a,b in capacities:
            for x in ('amount','extent'):
                for unit in (('cards','tokens') if train else ('beads','stamps','coins')):
                    for first in ops:
                        for second in ops:
                            if ((first,second) in held) != (split!='train'):
                                continue
                            def clause(op,n,arg):
                                if split=='transfer':
                                    return dict(full=f'count the complete sets of {n} in {arg}',
                                                left=f'find the remainder after removing all whole sets of {n} from {arg}',
                                                scale=f'take {n} copies of {arg} and count the total')[op]
                                return dict(full=f'count full groups of {n} from {arg}',
                                            left=f'count leftovers after grouping {arg} into sets of {n}',
                                            scale=f'give {n} points for each of {arg}')[op]
                            question=f"First {clause(first,a,x+' '+unit)}. Then {clause(second,b,'the first result')}. Return the final number."
                            rows.append(dict(a=a,b=b,name=x,first=first,second=second,
                                text=f'def compute({x}: int) -> int:\n    """{question} Input is 0 through 1024. Use integer arithmetic."""\n    return'))
    return out

def label(t):
    return f" {t['name']} {sign[t['first']]} {t['a']} {sign[t['second']]} {t['b']}\n\n"

def old_label(t):
    x,a,b=t['name'],t['a'],t['b']
    return dict(fullleft=f' {x} // {a} % {b}',fullscale=f' {x} // {a} * {a}',
                ceilceil=f' (({x} + {a} - 1) // {a} + {b} - 1) // {b}',
                ceilpad=f' (-(({x} + {a} - 1) // {a})) % {b}')[t['op']]+'\n\n'

def archive():
    return dict(combo=read(prev/'combo.json'),parts=list(parts()),**panels())

def decode(m):
    if m=='guard': models[m]=root/'guard.gguf'
    for key,rows in {**read(root/'plan.json'),**(archive() if m in ('after','guard') else {})}.items():
        for tag,h in headers.items():
            path=root/f'{m}.{key}.{tag}.json'
            save(path,generate(models[m],h,[t['text'] for t in rows]))
            print(path,flush=True)

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='freeze':
            root.mkdir()
            save(root/'plan.json',plan())
            print(sha256((root/'plan.json').read_bytes()).hexdigest(),flush=True)
        else:
            decode(m)
