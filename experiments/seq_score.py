"""Offline grading only. No candidate Python is executed."""
from pathlib import Path
import ast,json
from head_score import mark
from slie_cpp.slice_checks import verify
from slie_cpp.arithmetic_check import _parse,_terms

root=Path('runs/sequence-guard-01')
skills=['scope','slice','wrap','controls','books']


def read(file):
    return json.loads((root/file).read_text())


def wrap(raw,meta):
    sign,k,a,b=meta
    line,sep,_=raw.partition(b'\n')
    if not sep or not line.startswith(b' ') or len(line)>256:
        return False
    try:
        node=ast.parse(line.strip().decode('ascii'),mode='eval').body
        if not (isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mod)
                and isinstance(node.right,ast.Constant) and type(node.right.value)==int and node.right.value==k):
            return False
        numerator=_parse(b' '+ast.unparse(node.left).encode()+b'\n',a,b)
        got={p:v%k for p,v in _terms(numerator,a).items() if v%k}
        return got=={(1,0):1,(0,1):1 if sign=='+' else k-1}
    except (SyntaxError,ValueError,UnicodeError,RecursionError):
        return False


def grade(t,r):
    m=t['meta']
    raw=bytes.fromhex(r['raw'])
    if t['skill']=='python':
        return None
    if t['skill']=='wrap':
        return wrap(raw,m)
    if t['skill']=='slice':
        op,step,a,b=m
        def oracle(n,k):
            xs=tuple(range(n))
            return (xs[:k],xs[n-k:],xs[k:],xs[:n-k])[op][::step]
        return verify(a,b,raw,oracle).status=='pass'
    return mark(m,r)


def line(r):
    return bytes.fromhex(r['raw']).decode(errors='replace').split('\n')[0]


def score():
    tasks=read('test.json')
    assert [t['text'] for t in tasks]==read('prompts.json')
    assert not {t['text'] for t in tasks}&{r['text'] for r in read('train.json')}
    results={}
    for f in sorted(root.glob('*.*.json')):
        name,tag,ext=f.name.split('.')
        if tag not in ('plain','catalog'):
            continue
        answers=read(f.name)
        base=read(f'base.{tag}.json')
        flags=[grade(t,y) for t,y in zip(tasks,answers,strict=True)]
        results[name+'.'+tag]=dict(flags=flags,counts={k:sum(int(v) for t,v in zip(tasks,flags) if t['skill']==k) for k in skills},
          changed=[i for i,x in enumerate(flags) if x is None and line(answers[i])!=line(base[i])])
    for key,row in results.items():
        name,tag=key.split('.')
        old=results['base.'+tag]['flags']
        row['lost_base']=[i for i,(a,b) in enumerate(zip(old,row['flags'])) if a and not b]
        if name!='base' and all(name[:-1]+str(j)+'.'+tag in results for j in range(1,int(name[-1]))):
            row['forgotten']={}
            for j in range(1,int(name[-1])):
                then=results[name[:-1]+str(j)+'.'+tag]['flags']
                row['forgotten'][skills[j-1]]=[i for i,(a,b) in enumerate(zip(then,row['flags'])) if tasks[i]['skill']==skills[j-1] and a and not b]
        print(key,*row['counts'].values(),'lost',row['lost_base'],'drift',len(row['changed']),row.get('forgotten',''))
    (root/'scores.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    score()
