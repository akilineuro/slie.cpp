"""Narrow negative checks for integer mask contracts. Unknown syntax is inconclusive."""
import ast
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import confirm_feedback as confirm


def diagnose(t,row):
    """Recognize unconditional errors with plain int arguments and Python builtins."""
    if not row["ended"] or t.target!="^" or len(row["line"])>256:
        return None
    try:
        expr=ast.parse(row["line"].strip(" \t"),mode="eval").body
    except (SyntaxError,ValueError):
        return None

    def name(x):
        return isinstance(x,ast.Name) and x.id in (t.left,t.right)

    def xor(x):
        return (isinstance(x,ast.BinOp) and isinstance(x.op,ast.BitXor)
                and name(x.left) and name(x.right) and x.left.id!=x.right.id)

    def call(x,fn,n):
        return (isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id==fn
                and not x.keywords and len(x.args)==n)

    def error(reason):
        return dict(x=0,y=2,expected=2,error="TypeError",reason=reason)

    if isinstance(expr,ast.Constant) and type(expr.value) is int:
        x,y=(0,2) if expr.value!=2 else (0,1)
        return dict(x=x,y=y,expected=y,got=expr.value,reason="constant")
    if (isinstance(expr,ast.Call) and isinstance(expr.func,ast.Attribute)
            and expr.func.attr=="bit_count" and xor(expr.func.value) and not expr.args and not expr.keywords):
        return dict(x=0,y=2,expected=2,got=1,reason="population count")
    if not call(expr,"sum",1):
        return None
    arg=expr.args[0]
    if xor(arg):
        return error("sum of integer")
    if not isinstance(arg,ast.GeneratorExp) or len(arg.generators)!=1 or arg.generators[0].is_async:
        return None
    gen=arg.generators[0]
    it=gen.iter
    if name(it):
        return error("iteration over integer")
    if call(it,"zip",2) and all(map(name,it.args)):
        return error("zip of integers")
    if not call(it,"range",1):
        return None
    limit=it.args[0]
    if call(limit,"len",1) and name(limit.args[0]):
        return error("length of integer")
    if (isinstance(limit,ast.Constant) and type(limit.value) is int and 0<limit.value<=1024
            and isinstance(gen.target,ast.Name) and not name(gen.target) and gen.ifs):
        test=gen.ifs[0]
        if (isinstance(test,ast.Compare) and isinstance(test.left,ast.Subscript)
                and name(test.left.value) and isinstance(test.left.slice,ast.Name)
                and test.left.slice.id==gen.target.id):
            return error("indexing integer")
    return None


def diagnose_trial(root):
    spec=confirm.trial.read(root,"protocol")
    adapter=spec["adapter"]
    if not adapter or set(spec["groups"])!=set(confirm.GROUPS):
        raise ValueError("wrong protocol")
    result={}
    for b in ("cpu","metal"):
        result[b]={}
        for k,rows in confirm.trial.read(root,b).items():
            observations={t.name:diagnose(t,rows[t.name]) for g in ("primary","transfer") for t in confirm.GROUPS[g]}
            result[b][k]=observations
            print(b,k,dict(Counter(v["reason"] if v else "unclassified" for v in observations.values())))
    return result


if __name__=="__main__":
    root=Path(sys.argv[1])
    confirm.exp.save(root/"counterexamples.json",diagnose_trial(root))
