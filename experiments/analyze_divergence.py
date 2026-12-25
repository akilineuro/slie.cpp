"""Measure whether a verified earlier correction survives free generation."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_divergence as trial
from experiments.down_divergence import q
from experiments.analyze_contrast import diagnose
from experiments.token_traces import audit_answers
from experiments.analyze_operator_choices import analyze as check_choices


def compare_rows(tasks,reference,other):
    expected = {q.prompt(t) for t in tasks}
    if len(expected)!=len(tasks) or set(reference)!=expected or set(other)!=expected:
        raise ValueError("incomplete replay coverage")
    changed = []
    for t in tasks:
        p = q.prompt(t)
        a,b = reference[p],other[p]
        for row in (a,b):
            tokens = row.get("generated")
            if (type(tokens) is not list or not 1<=len(tokens)<=16
                    or any(type(i) is not int or not 0<=i<2**32 for i in tokens)
                    or not bytes.fromhex(row["raw"]) or not 0<row["first_ms"]<math.inf):
                raise ValueError("invalid replay trace")
        if (a["raw"],a["generated"])!=(b["raw"],b["generated"]):
            changed.append(dict(task=t[1],operator=t[0],old=q.semantic_hit(t,a),new=q.semantic_hit(t,b)))
    return dict(matches=len(tasks)-len(changed),changes=changed)


def decisions(tasks,ids,rows):
    counts = Counter()
    for t in tasks:
        p = q.prompt(t)
        item = rows[p]
        operand = ids[p+" "+t[2]][len(ids[p]):]
        if not operand:
            raise ValueError("empty operand")
        counts["first"] += item["generated"][0]==operand[0]
        counts["operand"] += tuple(item["generated"][:len(operand)])==operand
        counts["correct"] += q.semantic_hit(t,item)
        verdict = trial.check(t,bytes.fromhex(item["raw"]))
        counts[verdict.status] += 1
    return dict(counts,total=len(tasks))


def analyze(build,model,directory,*,trial=trial,labels=("operators","divergence")):
    # Require the independent fits, norms, full scores and operator diagnostics.
    check_choices(build,model,directory)
    a,b = [json.loads((directory/(name+".json")).read_text()) for name in labels]
    saved = json.loads((directory/"choices.json").read_text())
    names = ["base",a["evidence"]["digest"],b["evidence"]["digest"]]
    cpu = dict(zip(names,[a["before"],a["after"],b["after"]],strict=True))
    metal = saved.get("metal")
    if metal is not None and (set(metal)!={"1","4"} or any(set(rows)!=set(names) for rows in metal.values())):
        raise ValueError("wrong Metal versions")
    tasks = sum(trial.BANKS.values(),[])
    ids = q.encode(build/"slie",model,tasks)
    early = trial.divergences(ids,a["before"],a["repeat"])
    fresh = [t for group in trial.TRIPLES for t in group]
    # This subset is defined once from the frozen free-generation path.
    early_fresh = [t for t in fresh if diagnose(t,ids,a["before"][q.prompt(t)])[0]=="before_operator"]
    groups = dict(development=trial.DEVELOPMENT,early=[t for t,_ in early],
                  fresh=fresh,early_fresh=early_fresh,arithmetic=trial.ARITHMETIC)
    traces = [a["before"],a["repeat"],a["after"],a["shadow"],b["after"],b["shadow"]]
    if metal is not None:
        traces.extend(rows[name] for rows in metal.values() for name in names)
    result = {"verified_traces":audit_answers(build/"slie",model,traces)}
    for label,name in zip(("base",*labels),names,strict=True):
        rows = cpu[name]
        offsets = [(q.prompt(t),i-len(ids[q.prompt(t)])) for t,i in early]
        report = dict(early_nll=mean(rows[p]["losses"][i] for p,i in offsets),
                      early_hit=[t[1]+t[0] for t,_ in early if q.semantic_hit(t,rows[q.prompt(t)])],
                      cpu={k:decisions(g,ids,rows) for k,g in groups.items() if k!="arithmetic"})
        if metal is not None:
            one,four = metal["1"][name],metal["4"][name]
            report["metal_replay"] = compare_rows(tasks,one,four)
            report["cpu_to_metal"] = compare_rows(tasks,rows,one)
            report["metal"] = {k:decisions(g,ids,one) for k,g in groups.items() if k!="arithmetic"}
            report["metal_arithmetic"] = sum(q.semantic_hit(t,one[q.prompt(t)]) for t in trial.ARITHMETIC)
        result[label] = report
    return result


if __name__=="__main__":
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
