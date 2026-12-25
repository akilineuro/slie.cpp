"""Compare free answers and teacher-forced decisions on the fixed-signature triples."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_down_qualification import audit_contrast
from experiments.down_contrast import TRIPLES,q


def diagnose(task,ids,row):
    p = q.prompt(task)
    prefix = ids[p]
    operand = ids[p+" "+task[2]]
    full = ids[p+q.canonical(task)]
    op = len(operand)-len(prefix)
    if (len(full)-len(prefix)!=row["tokens"] or op<1 or len(operand)>=len(full)
            or operand[:len(prefix)]!=prefix or full[:len(operand)]!=operand):
        raise ValueError("misaligned answer")
    direct = q.semantic_hit(task,row)
    generated = row["generated"]
    if direct:
        kind = "correct"
    elif tuple(generated[:op])!=operand[len(prefix):]:
        kind = "before_operator"
    elif len(generated)<=op or generated[op]!=full[len(operand)]:
        kind = "operator"
    else:
        kind = "after_operator"
    return kind,row["predictions"][op]==full[len(operand)]


def analyze(rows,ids,groups=TRIPLES):
    result = {}
    triples = []
    identical = []
    for group in groups:
        if len({rows[q.prompt(t)]["raw"] for t in group})==1:
            identical.append(group[0][1])
        outcomes = [diagnose(t,ids,rows[q.prompt(t)]) for t in group]
        if all(choice for _,choice in outcomes):
            triples.append(group[0][1])
        for t,(kind,choice) in zip(group,outcomes,strict=True):
            counter = result.setdefault(t[0],Counter())
            counter[kind] += 1
            counter["conditional_correct"] += int(choice)
    return dict(operations=result,conditional_triples=triples,identical_outputs=identical)


def loss_changes(before,after,ids,groups=TRIPLES):
    """Partition total canonical NLL reduction. Every position belongs to exactly one part."""
    changes = {}
    for group in groups:
        for task in group:
            p = q.prompt(task)
            a,b = before[p],after[p]
            for row in (a,b):
                diagnose(task,ids,row)
                if len(row["losses"])!=row["tokens"]:
                    raise ValueError("misaligned token losses")
            index = len(ids[p+" "+task[2]])-len(ids[p])
            delta = [x-y for x,y in zip(a["losses"],b["losses"],strict=True)]
            parts = changes.setdefault(task[0],dict(operand=[],operator=[],suffix=[]))
            parts["operand"].extend(delta[:index])
            parts["operator"].append(delta[index])
            parts["suffix"].extend(delta[index+1:])
    result = {}
    for op,parts in changes.items():
        total = sum(map(len,parts.values()))
        # Use the same denominator so the parts add to token-weighted mean gain.
        result[op] = {key:math.fsum(values)/total for key,values in parts.items()}
    return result


def run(build,model,directory):
    names,groups,audit = ("unpaired","contrast"),TRIPLES,audit_contrast
    if (directory/"generated.json").exists():
        from experiments.audit_down_qualification import audit_generated
        from experiments import down_generated
        names,groups,audit = ("paths","generated"),down_generated.TRIPLES,audit_generated
    elif (directory/"paths.json").exists():
        from experiments.audit_down_qualification import audit_alternative_paths
        from experiments import down_paths
        names,groups,audit = ("existing","paths"),down_paths.TRIPLES,audit_alternative_paths
    elif (directory/"divergence.json").exists():
        from experiments.audit_down_qualification import audit_divergence
        from experiments import down_divergence
        names,groups,audit = ("operators","divergence"),down_divergence.TRIPLES,audit_divergence
    elif (directory/"margin.json").exists():
        from experiments.audit_down_qualification import audit_margin
        from experiments import down_margin
        names,groups,audit = ("assignment","margin"),down_margin.TRIPLES,audit_margin
    elif (directory/"assignment.json").exists():
        from experiments.audit_down_qualification import audit_assignment
        from experiments import down_assignment
        names,groups,audit = ("plain","assignment"),down_assignment.TRIPLES,audit_assignment
    elif (directory/"matched_ops.json").exists():
        from experiments.audit_down_qualification import audit_centered
        from experiments import down_centered
        names,groups,audit = ("matched_ops","centered"),down_centered.TRIPLES,audit_centered
    elif (directory/"conditional.json").exists():
        from experiments.audit_down_qualification import audit_alternative
        from experiments import down_alternative
        names,groups,audit = ("conditional","alternative"),down_alternative.TRIPLES,audit_alternative
    elif (directory/"xor_only.json").exists():
        from experiments.audit_down_qualification import audit_balanced
        from experiments import down_balanced
        names,groups,audit = ("xor_only","balanced"),down_balanced.TRIPLES,audit_balanced
    a,b = (json.loads((directory/(name+".json")).read_text()) for name in names)
    audit(a,b)
    ids = q.encode(build/"slie",model,[t for group in groups for t in group])
    runs = {"base":a["before"],names[0]:a["after"],names[1]:b["after"]}
    result = {name:analyze(rows,ids,groups) for name,rows in runs.items()}
    for name in names:
        result[name]["gain_contributions"] = loss_changes(runs["base"],runs[name],ids,groups)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
