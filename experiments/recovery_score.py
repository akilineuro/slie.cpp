"""Offline scoring. Interpret a bounded integer grammar, never execute outputs."""
import ast,operator
from collections import Counter
from recovery_data import root,before,read,save,models,panels,headers,sha256,combined
from meaning_score import hits,check,prior

def truth(t,x):
    a,b=t['a'],t['b']
    whole,left=divmod(x,a)
    packs=whole+int(left!=0)
    carriers,partial=divmod(packs,b)
    return dict(ceilceil=carriers+int(partial!=0),ceilpad=b-partial if partial else 0,
                fullleft=whole%b,fullscale=x-left)[t['op']]

def expression(node,name):
    if isinstance(node,ast.Name) and node.id==name:
        return lambda x:x
    if isinstance(node,ast.Constant) and type(node.value) is int and node.value<=1000000:
        return lambda x:node.value
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        f=expression(node.operand,name)
        return lambda x:-f(x)
    if isinstance(node,ast.BinOp):
        op={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
            ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}.get(type(node.op))
        if op:
            a,b=expression(node.left,name),expression(node.right,name)
            return lambda x:op(a(x),b(x))
    raise ValueError('unsupported')

def outcome(t,raw):
    try:
        line=raw.decode().split('\n')[0].strip()
        if len(line)>256:
            return 'unsupported'
        f=expression(ast.parse(line,mode='eval').body,t['name'])
        return 'pass' if all(f(x)==truth(t,x) for x in range(1025)) else 'wrong'
    except (ValueError,SyntaxError,ArithmeticError):
        return 'unsupported'

def score_combo():
    path=root/'combo.json'
    assert sha256(path.read_bytes()).hexdigest()=='59de777c069c7391a7bd36ff03269509d4ec4fba5d8c0fc154e37a5869033e2d'
    tasks=read(path)
    assert tasks==list(combined()) and len({t['text'] for t in tasks})==96
    assert not ({t['text'] for t in tasks}&{t['text'] for r in panels().values() for t in r})
    scores={}
    for m in models:
        for tag in headers:
            rec=read(root/f'{m}.combo.{tag}.json')
            verdicts=[outcome(t,bytes.fromhex(r['raw'])) for t,r in zip(tasks,rec,strict=True)]
            ids=[i for i,v in enumerate(verdicts) if v=='pass']
            scores[m+'.'+tag]=dict(ids=ids,counts=dict(Counter(verdicts)),
                                    passed_by_operation=dict(Counter(tasks[i]['op'] for i in ids)))
            print(m,tag,scores[m+'.'+tag])
    return scores

def grade(panel,rows,records):
    assert len(rows)==len(records)
    if panel=='variable':
        cases=read(prior/'variable.json')
        return {i for i,((n,b,op,_),r) in enumerate(zip(cases,records,strict=True))
                if check(n,b,op,bytes.fromhex(r['raw']))}
    return hits(panel,rows,records)[0]

def score_panel(panel,tag,rows):
    baseline=read(before/'scores.json')['panels'][tag+'.'+panel]['candidate']
    old=grade(panel,rows,read(before/f'candidate.{panel}.{tag}.json'))
    assert sorted(old)==baseline['ids']
    new=grade(panel,rows,read(root/f'repair.{panel}.{tag}.json'))
    gains=set(baseline['parent']['gains'])
    lost=set(baseline['parent']['lost'])
    out=dict(correct=len(new),prior=len(old),ids=sorted(new),dropped=sorted(old-new),
             improved=sorted(new-old),recovered=sorted(lost&new),previous_gains=len(gains),
             gains_lost=sorted(gains-new))
    print(tag,panel,len(old),len(new),len(old-new),len(lost&new),len(gains-new),len(gains))
    return out

if __name__=='__main__':
    audit=read(root/'audit.json')
    for m,key in [('repair','repair'),('before','source')]:
        assert sha256(models[m].read_bytes()).hexdigest()==audit[key]
    result=score_combo()
    save(root/'composition.json',result)
    report={tag+'.'+panel:score_panel(panel,tag,rows) for panel,rows in panels().items() for tag in headers}
    save(root/'scores.json',dict(combo=result,panels=report))
