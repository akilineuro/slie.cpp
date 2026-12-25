"""Strict post-generation scoring of bounded quadratic expressions."""
from head_decode import Path,read,sys,json
from slie_cpp.arithmetic_check import _parse,_terms,_value
from itertools import product


def mark(t,row):
    op,k,a,b,_=t
    raw,sep,_=bytes.fromhex(row['raw']).partition(b'\n')
    try:
        expr=_parse(raw+sep,a,b)
    except (SyntaxError,ValueError):
        return False
    ca,cb=[(k,k),(k,-k),(k,1),(1,-k)][op]
    exact={p:v for p,v in _terms(expr,a).items() if v}=={(1,0):ca,(0,1):cb}
    def target(x,y):
        return ((x+y)*k,(x-y)*k,x*k+y,x-y*k)[op]
    grid=all(_value(expr,{a:x,b:y})==target(x,y) for x,y in product((-5,0,2,7),repeat=2))
    if exact!=grid:
        raise ValueError('grading disagreement')
    return exact


def summarize(root,tag):
    tasks=read(root/'tasks.json')
    rows=read(root/tag/'out.json')
    routes=read(root/tag/'routes.json')
    assert [t[-1] for t in tasks]==read(root/'prompts.json')
    assert len(routes)==len(tasks)==len(rows)
    groups={}
    for name,idx in read(root/'groups.json').items():
        flags=[[mark(tasks[i],rows[i][v]) for i in idx] for v in ('previous','current')]
        x,y=flags
        groups[name]=dict(n=len(idx),before=sum(x),after=sum(y),
           gains=[i for i,a,b in zip(idx,x,y) if b and not a],
           losses=[i for i,a,b in zip(idx,x,y) if a and not b],
           pointers=sum(routes[i]['offset']>=0 for i in idx),
           changes=sum(rows[i]['previous']!=rows[i]['current'] for i in idx))
    return groups


if __name__=='__main__':
    root=Path(sys.argv[1])
    for tag in read(root/'headers.json'):
        if (root/tag/'out.json').exists():
            groups=summarize(root,tag)
            print(tag,[(k,r['before'],r['after'],r['losses'],r['pointers']) for k,r in groups.items()])
            (root/tag/'scores.json').write_text(json.dumps(groups,indent=2))
