"""Grade only saved native responses. Interpret bounded integer expressions offline."""
from chain_data import *
from recovery_score import grade,expression,outcome,ast,Counter

def calc(op,x,n):
    if op=='scale': return x*n
    return divmod(x,n)[int(op=='left')]

def evaluate(t,raw):
    try:
        line=raw.decode().split('\n')[0].strip()
        if len(line)>256: return 'unsupported'
        tree=ast.parse(line,mode='eval').body
        f=expression(tree,t['name'])
        values=[f(x) for x in range(1025)]
        def matches(a,b):
            return all(y==calc(b,calc(a,x,t['a']),t['b']) for x,y in enumerate(values))
        if matches(t['first'],t['second']):
            return 'pass'
        if all(y==calc(t['first'],x,t['a']) for x,y in enumerate(values)):
            return 'first_only'
        if any(matches(a,b) for a in ops for b in ops if (a,b) not in held):
            return 'trained_pair_equivalent'
        return 'other'
    except (SyntaxError,ValueError,ArithmeticError):
        return 'unsupported'

def score_chains(stages=('before','after','guard')):
    assert sha256((root/'plan.json').read_bytes()).hexdigest()=='e032fe115fc204d27b69b5513de457c484feb54dabec02746a2e3ae7663a5268'
    data=read(root/'plan.json')
    assert data==plan()
    out={}
    for bank,rows in data.items():
        for m in stages:
            for tag in headers:
                records=read(root/f'{m}.{bank}.{tag}.json')
                verdicts=[evaluate(t,bytes.fromhex(r['raw'])) for t,r in zip(rows,records,strict=True)]
                ids=[i for i,v in enumerate(verdicts) if v=='pass']
                bypair=Counter(rows[i]['first']+'-'+rows[i]['second'] for i in ids)
                print(bank,m,tag,dict(Counter(verdicts)),dict(bypair),flush=True)
                out[f'{bank}.{m}.{tag}']=dict(ids=ids,verdicts=verdicts,pairs=dict(bypair))
    return out

def retention(stage):
    result={}
    for key,rows in archive().items():
        for tag in headers:
            passed=[]
            for path in [prev/(f'parts.{tag}.json' if key=='parts' else f'repair.{key}.{tag}.json'),
                         root/f'{stage}.{key}.{tag}.json']:
                records=read(path)
                assert len(records)==len(rows)
                if key=='combo':
                    hits={i for i,(t,r) in enumerate(zip(rows,records)) if outcome(t,bytes.fromhex(r['raw']))=='pass'}
                else:
                    hits=grade(key,rows,records)
                passed.append(hits)
            a,b=passed
            if key not in ('parts','combo'):
                assert sorted(a)==read(prev/'scores.json')['panels'][tag+'.'+key]['ids']
            print(key,tag,len(a),len(b),len(a-b),len(b-a))
            result[key+'.'+tag]=dict(before=sorted(a),after=sorted(b),lost=sorted(a-b),gained=sorted(b-a))
    return result

if __name__=='__main__':
    audit=read(root/'audit.json')
    for m,k in [('before','source'),('after','after')]:
        assert sha256(models[m].read_bytes()).hexdigest()==audit[k]
    assert sha256((root/'guard.gguf').read_bytes()).hexdigest()==read(root/'guard.audit.json')['digest']
    save(root/'scores.json',dict(chains=score_chains(),retention=retention('guard'),initial=retention('after')))
