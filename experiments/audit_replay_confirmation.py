"""Check the literal result against the requested binding without executing Python."""
import ast
import json
import math
from pathlib import Path
import sys

import replay_confirmation as trial
from replay_confirmation import check, ARMS, BACKENDS
from audit_return_replay import correct, compare


def verify(prompt, answer, key, expected):
    first, newline, _ = answer.partition("\n")
    if not newline or not first.isascii() or len(first)>128 or "#" in first or ";" in first:
        return False
    try:
        module=ast.parse(prompt+first+"\n")
    except (ValueError,SyntaxError,RecursionError):
        return False
    if len(module.body)!=3 or not isinstance(module.body[-1],ast.FunctionDef):
        return False
    binding={node.targets[0].id:node.value.value for node in module.body[:2]}
    check(binding[key]==expected, "assignment mismatch")
    body=module.body[-1].body
    if not isinstance(body[-1],ast.Return):
        return False
    value=body[-1].value
    return (isinstance(value,ast.Constant) and type(value.value) is int and value.value==expected
            and first.strip(" \t")==str(expected))


def score(tasks, answers):
    hits={"familiar":[],"novel":[]}
    for i,((prompt,value),answer) in enumerate(zip(tasks,answers,strict=True)):
        keys=[name for name in trial.KEYS if name in prompt.split("def ",1)[1]]
        check(len(keys)==1,"ambiguous request")
        success=verify(prompt,answer,keys[0],value)
        check(success==correct(answer,value),"literal checks disagree")
        hits["familiar" if i%4<2 else "novel"].append(success)
    return hits


def audit(source,out):
    spec=trial.plan(source)
    check(json.loads((out/"plan.json").read_text())==json.loads(json.dumps(spec)), "confirmation drift")
    records={}
    for backend in BACKENDS:
        for arm in ARMS:
            row=json.loads((out/f"{backend}-{arm}.json").read_text())
            fit=json.loads((source/f"{arm}.json").read_text())["fit"]
            check(row["backend"]==backend and row["arm"]==arm and row["adapter"]==fit["adapter_id"]
                  and 0<row["seconds"]<math.inf,"wrong condition")
            flags=score(spec["tasks"],row["answers"])
            records[backend,arm]=(flags,row["answers"])
            before=records[backend,"parent"][0]
            print(backend,arm,{k:[sum(v),*compare(before[k],v)] for k,v in flags.items()})
    for arm in ARMS:
        a,b=(records[backend,arm] for backend in BACKENDS)
        print(arm,"different completions",sum(x!=y for x,y in zip(a[1],b[1],strict=True)),
              "different verdicts",sum(x!=y for k in a[0] for x,y in zip(a[0][k],b[0][k],strict=True)))


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
