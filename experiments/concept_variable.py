"""Exploratory transfer across function signatures after the checkpoint was locked."""
import ast
from concept_data import root,models,headers,save,Packing,verify,read
from bake_heads_eval import generate

def tasks():
    for n,b in [('size','capacity'),('units','limit'),('volume','span'),('amount','batch')]:
        for stem,packing,padding in [
            ('Put {n} bulbs into crates that hold {b} bulbs each. Fill every crate before starting another.',
             'Return the number of crates needed.', 'Return how many slots remain empty in the crates taken.'),
            ('A disk stores {n} bytes in sectors of {b} bytes.',
             'Return the fewest sectors required.', 'Return the extra bytes needed to fill the last sector, zero if exact.'),
            ('Arrange {n} chairs in rows of {b}, using the smallest possible number of rows.',
             'Return the row count.', 'Return how many more chairs fit in the rows used.')]:
            for op,q in [('ceil',packing),('pad',padding)]:
                doc=(stem+' '+q).format(n=n,b=b)
                yield n,b,op,f'def compute({n}: int, {b}: int) -> int:\n    """{doc} {n} is 0 through 1024. {b} is 2 through 16. Use integer arithmetic."""\n    return'

def check(n,b,op,raw):
    first,sep,_=raw.partition(b'\n')
    if not sep or not first.startswith(b' ') or len(first)>256 or b'#' in first or b'\\' in first:
        return False
    for k in range(2,17):
        class Bind(ast.NodeTransformer):
            def visit_Name(self,node):
                return ast.Constant(k) if node.id==b else node
        try:
            expr=ast.parse(first.strip().decode('ascii'),mode='eval')
            if len(list(ast.walk(expr)))>48:
                return False
            replaced=ast.unparse(Bind().visit(expr)).encode()
        except (ValueError,SyntaxError,RecursionError):
            return False
        if verify(Packing(n,k,op,0),b' '+replaced+b'\n')!='pass':
            return False
    return True

if __name__=='__main__':
    cases=list(tasks())
    assert len({x[-1] for x in cases})==24
    save(root/'variable.json',cases)
    for name,model in models.items():
        for tag,h in headers.items():
            save(root/f'{name}.variable.{tag}.json',generate(model,h,[x[-1] for x in cases]))
    scores={}
    for name in models:
        for tag in headers:
            out=read(root/f'{name}.variable.{tag}.json')
            good=[check(n,b,op,bytes.fromhex(r['raw'])) for (n,b,op,_),r in zip(cases,out,strict=True)]
            print(name,tag,sum(good[::2]),sum(good[1::2]),flush=True)
            scores[name+'.'+tag]=good
    save(root/'variable-scores.json',scores)
