"""Offline, bounded integer interpretation. Generated text never runs as Python."""
import ast,operator,re
from steps_data import *
from chain_score import calc,evaluate,grade,outcome

inputs=list(range(1025))
operators={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
           ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}

def vector(node,env):
    if isinstance(node,ast.Name):
        return env[node.id]
    if isinstance(node,ast.Constant) and type(node.value) is int and abs(node.value)<=10**6:
        return [node.value]*len(inputs)
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        return [-v for v in vector(node.operand,env)]
    if isinstance(node,ast.BinOp):
        op=operators[type(node.op)]
        left=vector(node.left,env)
        right=vector(node.right,env)
        return list(map(op,left,right))
    raise ValueError('unsupported expression')

def grade_body(t,raw):
    result=dict(first=False,second=False,answer=False,uses_variable=False,valid=False)
    try:
        text=raw.decode()
        if len(text)>512: return result
        tree=ast.parse(f"def compute({t['name']}):\n"+text)
        if len(tree.body)!=1: return result
        nodes=tree.body[0].body
        if not (1<=len(nodes)<=3): return result
        env={t['name']:inputs}
        changed={}
        expected=[calc(t['first'],x,t['a']) for x in inputs]
        second=[calc(t['second'],x,t['b']) for x in inputs]
        target=[calc(t['second'],x,t['b']) for x in expected]
        for j,node in enumerate(nodes):
            if isinstance(node,ast.Return) and j==len(nodes)-1:
                y=vector(node.value,env)
                result.update(valid=True,answer=y==target)
                # The intervention removes access to the original input, so a
                # return that bypasses the assigned variable cannot qualify.
                if j:
                    result['second']=vector(node.value,changed)==second
                result['uses_variable']=result['answer'] and result['first'] and result['second']
                break
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                k,expr=node.targets[0].id,node.value
            elif isinstance(node,ast.AugAssign) and isinstance(node.target,ast.Name):
                k=node.target.id
                expr=ast.BinOp(left=node.target,op=node.op,right=node.value)
            else:
                return result
            env[k]=vector(expr,env)
            if j==0:
                result['first']=env[k]==expected
                changed[k]=inputs
            else:
                try:
                    changed[k]=vector(expr,changed)
                except (KeyError,ArithmeticError):
                    changed.pop(k,None)
    except (SyntaxError,ValueError,ArithmeticError,KeyError):
        pass
    return result

def difference(a,b):
    return dict(before=sorted(a),after=sorted(b),gained=sorted(b-a),lost=sorted(a-b))

def compare(key,rows,tag):
    sets=[]
    for m in models:
        records=read(root/f'{m}.body.{key}.{tag}.json')
        tested=[grade_body(t,bytes.fromhex(r['raw'])) for t,r in zip(rows,records,strict=True)]
        sets.append({k:{i for i,r in enumerate(tested) if r[k]} for k in tested[0]})
    return {k:difference(sets[0][k],sets[1][k]) for k in sets[0]}

def single(key,rows,tag):
    sets=[]
    for m in models:
        path=(prior/f'guard.{key}.{tag}.json' if m=='before' and key!='fresh_pairs'
              else root/f'{m}.single_{key}.{tag}.json')
        records=read(path)
        sets.append({i for i,(t,r) in enumerate(zip(rows,records,strict=True))
                     if evaluate(t,bytes.fromhex(r['raw']))=='pass'})
    return difference(*sets)

def retention(key,rows,tag):
    a=set(read(prior/'scores.json')['retention'][key+'.'+tag]['after'])
    records=read(root/f'after.{key}.{tag}.json')
    if key=='combo':
        b={i for i,(t,r) in enumerate(zip(rows,records,strict=True)) if outcome(t,bytes.fromhex(r['raw']))=='pass'}
    else:
        b=grade(key,rows,records)
    return difference(a,b)

def fact_check(tag):
    a=set(read(prior/'guard.facts.json')['guard.'+tag]['ids'])
    records=read(root/f'after.facts.{tag}.json')
    b=set()
    for i,((_,_,answer),r) in enumerate(zip(questions,records,strict=True)):
        line=bytes.fromhex(r['raw']).decode(errors='replace').split('\n')[0].strip()
        if re.fullmatch(r'[+-]?[0-9]+',line) and int(line)==answer:
            b.add(i)
    return difference(a,b)

def counts(v):
    return [len(v[k]) for k in ('before','after','gained','lost')]

if __name__=='__main__':
    audit=read(root/'audit.json')
    assert sha256((root/'plan.json').read_bytes()).hexdigest()=='9dd5fba3b7d6a7984dcc36e70e0e56389a12522a63049779f7b1b5ede4ba0c41'
    assert data()==read(root/'plan.json')
    for m,k in [('before','source'),('after','after')]:
        assert sha256(models[m].read_bytes()).hexdigest()==audit[k]
    report={}
    for tag in headers:
        out=report[tag]=dict(body={},single={},replay={})
        for key,rows in data().items():
            c=out['body'][key]=compare(key,rows,tag)
            s=out['single'][key]=single(key,rows,tag)
            print(tag,key,{k:counts(v) for k,v in c.items()},'single',counts(s))
        for key,rows in archive().items():
            out['replay'][key]=retention(key,rows,tag)
        out['replay']['facts']=fact_check(tag)
        print(tag,{k:counts(v) for k,v in out['replay'].items()})
    save(root/'scores.json',report)
