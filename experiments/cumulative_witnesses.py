"""Audit every training failure without treating unsupported syntax as proof of error."""
import ast
import json
from cumulative_fit import OUT,prior,check,r,transfer
from slie_cpp import range_checks


def evidence(task,line):
    _,first,second = transfer.specification(task)
    for label,verify in (("slice",transfer.verify),("range",range_checks.verify)):
        a,b = [verify(*task[2:4],line,fn,limit=64) for fn in (first,second)]
        check(a==b,"disagreement")
        if a.status=="wrong":
            check(a.witness is not None,"missing witness")
            return [label,*a.witness]
        check(a.status=="unsupported","correct answer")
    if not line.endswith(b"\n"):
        return ["incomplete"]
    try:
        ast.parse(line.strip().decode("ascii"),mode="eval")
    except SyntaxError:
        return ["syntax"]
    # Two exact, hand-reviewed expressions outside the primary grammar.
    # Evaluate only the fixed index operations below, never generated code.
    if task[:4]==["head",9,"items","m"] and line==b" items[:m * 9]\n":
        n,k = 2,1
        got = tuple(range(n))[:k*9]
    elif task[:4]==["drop",7,"stream","size"] and line==b" stream[size:7:74]\n":
        n,k = 8,0
        got = tuple(range(n))[k:7:74]
    else:
        raise ValueError("unresolved answer")
    check(first(n,k)==second(n,k)!=got,"invalid witness")
    return ["reviewed",n,k,first(n,k),got]


def audit():
    plan = r.read(OUT/"plan.json")
    spec = r.read(prior.TARGET/"guard"/"plan.json")
    result = {}
    for fmt,group in plan["groups"].items():
        bank = prior.load(fmt,"full")
        ids = group["repairs"]
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for i in ids for x in bank[i]})
        result[fmt] = {i:evidence(spec["tasks"][i],transfer.line(bank[i],pieces,spec["lengths"][i]))
                       for i in ids}
    return result


if __name__=="__main__":
    print(json.dumps(audit()))
