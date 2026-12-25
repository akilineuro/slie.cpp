"""Post-hoc sensitivity to demonstration order on already evaluated masks."""
from itertools import permutations
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.intent_trial import RUBRIC,OPS,choose,scores,encode
from experiments.intent_eval import TRAIN,ALL,BANKS,load_candidate,q,code_task
from experiments.analyze_intent import validate_score,correct,changes

ORDERS = ["".join(p) for p in permutations("&|^")]


def template(order):
    if order not in ORDERS:
        raise ValueError("invalid demonstration order")
    lines = RUBRIC.splitlines(keepends=True)
    blocks = {op:lines[i]+lines[i+1] for op,i in zip("&|^",(1,3,5),strict=True)}
    header = lines[0]+"".join(blocks[op] for op in order)
    return lambda desc:header+"# "+desc+"\nresult = x"


def aggregate(rows,ops):
    if set(rows)!=set(ORDERS):
        raise ValueError("missing demonstration order")
    decisions = [validate_score(row,ops) for row in rows.values()]
    mean = {op:math.fsum(row[op] for row in rows.values())/len(ORDERS) for op in OPS}
    # The geometric mean defines only the three-way decision. There is
    # no full-vocabulary winner for this aggregate.
    return choose(mean),len(set(decisions))


def analyze(out,data):
    branches = json.loads((out/"1.json").read_text())
    saved = json.loads((out/"metal.json").read_text())
    candidate = load_candidate(out)
    ops = saved["ops"]
    tasks = ALL[len(TRAIN):]
    if set(data)!=set(ORDERS):
        raise ValueError("missing order")
    results = {}
    for name,version in (("base","base"),("fit",candidate.digest)):
        cases = {}
        for order,rows in data.items():
            if set(rows)!={"base",candidate.digest}:
                raise ValueError("wrong selector")
            if order==ORDERS[0] and rows[version]!=saved["rows"][version][len(TRAIN):]:
                raise ValueError("changed reference")
            cases[order] = dict(zip(tasks,rows[version],strict=True))
        results[name] = {}
        for k,group in BANKS.items():
            if k=="training":
                continue
            outcomes = []
            direct,routed = [],[]
            for t in group:
                rows = {o:cases[o][t] for o in ORDERS}
                op,n = aggregate(rows,ops)
                outcomes.append((op==t[0],n,choose(rows[ORDERS[0]])==t[0]))
                original = branches["direct"][q.prompt(t)]
                selected = branches["writer"][q.prompt(code_task(t[1:4],op))] if n==1 else original
                direct.append(correct(t,original))
                routed.append(correct(t,selected))
            results[name][k] = dict(per_order={o:sum(choose(cases[o][t])==t[0] for t in group)
                                                for o in ORDERS},
                unanimous_route=dict(correct=sum(routed),direct=sum(direct),**changes(direct,routed)),
                count=len(group),changed=sum(n>1 for _,n,_ in outcomes),
                aggregate=sum(a for a,_,_ in outcomes),
                wins=sum(a and not b for a,_,b in outcomes),
                losses=sum(b and not a for a,_,b in outcomes))
    return results


def run(build,model,out):
    cli = build/"slie"
    candidate = load_candidate(out)
    tasks = ALL[len(TRAIN):]
    data = {}
    for order in ORDERS:
        prefixes,ops = encode(cli,model,tasks,template=template(order))
        data[order] = scores(cli,model,prefixes,ops,candidate,log=sys.stderr)
        print(order,file=sys.stderr,flush=True)
    return dict(report=analyze(out,data),scores=data)


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
