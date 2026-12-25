"""Score frozen repairs by symbolic expansion independent of example evaluation."""
import ast
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.formula_trial import tasks,plan,SPLITS,q,audit_answers
from slie_cpp.formula_checks import parse,verdict,select


def expand(node,left):
    if isinstance(node,ast.Name):
        return Counter({(1,0) if node.id==left else (0,1):1})
    if isinstance(node,ast.Constant):
        return Counter({(0,0):node.value})
    if isinstance(node,ast.UnaryOp):
        arg = expand(node.operand,left)
        return Counter({k:-v for k,v in arg.items()}) if isinstance(node.op,ast.USub) else arg
    a,b = expand(node.left,left),expand(node.right,left)
    if isinstance(node.op,ast.Add):
        a.update(b)
        return a
    if isinstance(node.op,ast.Sub):
        a.subtract(b)
        return a
    if isinstance(node.op,ast.Pow):
        b = a
    elif not isinstance(node.op,ast.Mult):
        raise ValueError("unsupported product")
    result = Counter()
    for (i,j),v in a.items():
        for (m,n),w in b.items():
            result[i+m,j+n] += v*w
    return result


def exact(left,right,coeff,raw):
    try:
        node = parse(left,right,raw)
    except ValueError:
        return False
    powers = [(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)]
    expected = dict(zip(powers,coeff,strict=True))
    actual = expand(node,left)
    return all(actual[k]==expected.get(k,0) for k in actual.keys()|expected.keys())


def analyze(build,model,out):
    if json.loads((out/"plan.json").read_text())!=json.loads(json.dumps(plan())):
        raise ValueError("plan changed")
    first,second = json.loads((out/"answers.json").read_text())
    keys = {q.prompt(t) for *_,base,retry in tasks() for t in (base,retry)}
    if first.keys()!=keys or second.keys()!=keys or any(
            first[k][f]!=second[k][f] for k in keys for f in ("raw","generated")):
        raise ValueError("incomplete or inconsistent replay")
    count = audit_answers(build/"slie",model,[first,second])
    scores = {s:Counter() for s in SPLITS}
    for split,coeff,cases,base,retry in tasks():
        a,b = base[2:4]
        direct,example = (bytes.fromhex(first[q.prompt(t)]["raw"]) for t in (base,retry))
        chosen = select(a,b,cases,direct,example)
        d,e,c = (exact(a,b,coeff,t) for t in (direct,example,chosen))
        vd,ve = (verdict(a,b,cases,t) for t in (direct,example))
        if (d and vd!="pass") or (e and ve!="pass"):
            raise ValueError("inconsistent fixture or evaluator")
        scores[split].update(dict(direct=d,examples=e,selected=c,wins=c and not d,
            losses=d and not c,example_losses=d and not e,unknown=vd=="unknown",
            false_switches=chosen!=direct and not c,false_passes=(vd=="pass" and not d)+(ve=="pass" and not e),
            retries=vd=="fail",switches=chosen!=direct))
    rule = plan()
    passed = (all(scores[s]["wins"] for s in rule["require_gain"]) and
              sum(r["losses"] for r in scores.values())<=rule["max_losses"] and
              sum(r["false_switches"] for r in scores.values())<=rule["max_false_switches"])
    return dict(scores=scores,checked=count,passed=passed,release=False)


if __name__=="__main__":
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),indent=2))
