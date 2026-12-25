"""Measure instruction sensitivity separately from overall operator preference."""
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.collect_operator_choices import OPS,TASKS,TRIPLES,PACKET,inputs,q
from experiments.audit_down_qualification import audit_alternative
from experiments.down_scores import split

HEADER = "row\tadapter\tposition\ttarget\tpredicted\tnll"


def parse(lines,names,prefixes,operators,separate):
    it = iter(lines)
    if next(it,None)!=HEADER or len(set(names))!=len(names) or list(operators)!=list(OPS):
        raise ValueError("bad comparison header or identities")
    results = {name:[] for name in names}
    for index,prefix in enumerate(prefixes):
        for name in names:
            results[name].append({})
        order = ([(n,k) for k in OPS for n in names] if separate else
                 [(n,k) for n in names for k in OPS])
        for name,op in order:
            fields = next(it,"").split("\t")
            row = index*3+OPS.index(op) if separate else index
            if fields[:4]!=[str(row),name,str(len(prefix)),str(operators[op])] or len(fields)!=6:
                raise ValueError("misaligned operator score")
            prediction,loss = int(fields[4]),float(fields[5])
            if not 0<=prediction<2**32 or not 0<=loss<math.inf:
                raise ValueError("invalid operator score")
            result = results[name][-1]
            if result.setdefault("prediction",prediction)!=prediction:
                raise ValueError("inconsistent full-vocabulary winner")
            result[op] = loss
        for name in names:
            record = results[name][-1]
            if math.fsum(math.exp(-record[k]) for k in OPS)>1+1e-10:
                raise ValueError("invalid operator probability mass")
            for op in OPS:
                if record["prediction"]==operators[op] and record[op]>min(record[k] for k in OPS):
                    raise ValueError("inconsistent winner rank")
    if next(it,None) is not None:
        raise ValueError("surplus scores")
    return results


def contrast(rows):
    # Rows are instructions, columns are candidate NLLs. Assignment scores
    # cancel any common preference for one token across the three instructions.
    if len(rows)!=3:
        raise ValueError("expected one triple")
    def cost(order):
        return math.fsum(row[k] for row,k in zip(rows,order,strict=True))
    gap = min(cost(order) for order in permutations(OPS) if order!=tuple(OPS))-cost(OPS)
    margins = {op:min(row[k] for k in OPS if k!=op)-row[op] for op,row in zip(OPS,rows,strict=True)}
    best = min(cost(order) for order in permutations(OPS))
    assignment_nll = cost(OPS)-best+math.log(math.fsum(math.exp(best-cost(order)) for order in permutations(OPS)))
    return dict(assignment_gap=gap,margins=margins,assignment_nll=assignment_nll)


def summarize(rows,operators,triples=TRIPLES):
    if len(rows)!=len(TASKS):
        raise ValueError("incomplete task set")
    groups = {t[0][1]:contrast(rows[i*3:i*3+3]) for i,t in enumerate(triples)}
    by_op = {}
    for j,op in enumerate(OPS):
        # Log odds versus the geometric mean of the two competing probabilities.
        scores = [mean(row[k] for k in OPS if k!=op)-row[op] for row in rows[:-1]]
        preferred = scores[j::3]
        others = [value for i,value in enumerate(scores) if i%3!=j]
        by_op[op] = dict(mean_preference=mean(scores),instruction_effect=mean(preferred)-mean(others),
                         top=sum(row["prediction"]==operators[op] for row in rows[j:-1:3]),
                         selected=sum(row["prediction"]==operators[op] for row in rows[:-1]))
    margins = [group["margins"][op] for group in groups.values() for op in OPS]
    penalties = [max(0.,1.-m)+math.log1p(math.exp(-abs(1.-m))) for m in margins]
    return dict(operations=by_op,groups=groups,packet=rows[-1],
                margin_loss=mean(penalties),unit_margin_count=sum(m>=1. for m in margins),
                operator_nll=mean(row[OPS[i%3]] for i,row in enumerate(rows[:-1])),
                assignment_nll=mean(g["assignment_nll"] for g in groups.values()),
                strict_assignments=sum(v["assignment_gap"]>1e-9 for v in groups.values()),
                correct=sum(t["top"] for t in by_op.values()),
                outside=24-sum(t["selected"] for t in by_op.values()))


def decompose(base,updated,triples=TRIPLES):
    """Split each centered log-probability change into shared and varying parts."""
    if len(base)!=len(TASKS) or len(updated)!=len(TASKS):
        raise ValueError("incomplete operator comparison")
    groups = {}
    shared,total = 0.,0.
    for i,triple in enumerate(triples):
        changes = []
        for j in range(3):
            a,b = base[3*i+j],updated[3*i+j]
            delta = {k:a[k]-b[k] for k in OPS}
            center = mean(delta.values())
            changes.append({k:delta[k]-center for k in OPS})
        common = {k:mean(row[k] for row in changes) for k in OPS}
        shared += 3*sum(v*v for v in common.values())
        total += sum(v*v for row in changes for v in row.values())
        groups[triple[0][1]] = dict(common=common,
            interaction=[{k:r[k]-common[k] for k in OPS} for r in changes])
    # Half squared norm per group, matching the centered training objective.
    return dict(shared_fraction=shared/total if total else None,shared_penalty=shared/(6*len(triples)),
                interaction_energy=(total-shared)/(6*len(triples)),groups=groups)


def margin_transitions(base,updated):
    """Compare each token decision to its strongest in-triple competitor."""
    before,after = base["groups"],updated["groups"]
    if not before or before.keys()!=after.keys():
        raise ValueError("different signature sets")
    result = {}
    for op in OPS:
        moves = [(name,group["margins"][op],after[name]["margins"][op])
                 for name,group in before.items()]
        result[op] = dict(
            mean_gain=mean(b-a for _,a,b in moves),
            crossed_up=[name for name,a,b in moves if a<=1e-9<b],
            crossed_down=[name for name,a,b in moves if b<=1e-9<a],
            improved_but_behind=[name for name,a,b in moves if a+1e-9<b<-1e-9],
            widened_deficit=[name for name,a,b in moves if b+1e-9<a<-1e-9])
    return result


def ablate(base,updated,groups,triples=TRIPLES):
    """Descriptive three-way ranking with either component of a measured change.

    This uses all three instructions together, so it is not a generation score.
    Ties within 1e-9 nats receive no credit.
    """
    if len(base)!=len(updated) or len(base)!=3*len(triples)+1:
        raise ValueError("incomplete ablation")
    result = {}
    for name in ("base","shared_only","interaction_only","both"):
        hits = set()
        for i,triple in enumerate(triples):
            group = groups[triple[0][1]]
            for j,op in enumerate(OPS):
                index = 3*i+j
                costs = {k:base[index][k] for k in OPS}
                if name=="both":
                    costs = updated[index]
                elif name!="base":
                    delta = group["common"] if name=="shared_only" else group["interaction"][j]
                    costs = {k:costs[k]-delta[k] for k in OPS}
                if min(costs[k] for k in OPS if k!=op)-costs[op]>1e-9:
                    hits.add(triple[0][1]+"/"+op)
        if name=="base":
            frozen = hits
        result[name] = dict(correct=len(hits),wins=sorted(hits-frozen),losses=sorted(frozen-hits))
    return result


def verify_trial(source,tasks,ids,rows,full):
    differences = []
    for t,row,detail in zip(tasks,rows,full,strict=True):
        p = q.prompt(t)
        index = len(ids[p+" "+t[2]])-len(ids[p])
        expected = source[p]
        if detail!=list(zip(expected["predictions"],expected["losses"],strict=True)):
            raise ValueError(f"original trial score mismatch for {t[1]} {t[0]}, check SLIE_THREADS and build")
        if row["prediction"]!=detail[index][0]:
            raise ValueError("winner differs across scoring boundaries")
        difference = abs(row[t[0]]-detail[index][1])
        differences.append(difference)
    return dict(max_abs_difference=max(differences),above_1e_5=sum(d>1e-5 for d in differences))


def analyze(build,model,directory,filename="choices.json"):
    labels,audit,tasks = ("base","conditional","alternative"),audit_alternative,TASKS
    splits = [("evaluation",TRIPLES)]
    if (directory/"generated.json").exists():
        from experiments.audit_down_qualification import audit_generated
        from experiments import down_generated as trial
        labels,audit = ("base","paths","generated"),audit_generated
        tasks = trial.MATCHED+[t for group in trial.TRIPLES for t in group]+[PACKET]
        splits = [("training",TRIPLES),("evaluation",trial.TRIPLES)]
    elif (directory/"paths.json").exists():
        from experiments.audit_down_qualification import audit_alternative_paths
        from experiments import down_paths as trial
        labels,audit = ("base","existing","paths"),audit_alternative_paths
        tasks = trial.MATCHED+[t for group in trial.TRIPLES for t in group]+[PACKET]
        splits = [("training",TRIPLES),("evaluation",trial.TRIPLES)]
    elif (directory/"divergence.json").exists():
        from experiments.audit_down_qualification import audit_divergence
        from experiments import down_divergence as trial
        labels,audit = ("base","operators","divergence"),audit_divergence
        tasks = trial.MATCHED+[t for group in trial.TRIPLES for t in group]+[PACKET]
        splits = [("training",TRIPLES),("evaluation",trial.TRIPLES)]
    elif (directory/"margin.json").exists():
        from experiments.audit_down_qualification import audit_margin
        from experiments import down_margin as trial
        labels,audit = ("base","assignment","margin"),audit_margin
        tasks = trial.MATCHED+[t for group in trial.TRIPLES for t in group]+[PACKET]
        splits = [("training",TRIPLES),("evaluation",trial.TRIPLES)]
    elif (directory/"assignment.json").exists():
        from experiments.audit_down_qualification import audit_assignment
        from experiments import down_assignment as trial
        labels,audit = ("base","plain","assignment"),audit_assignment
        tasks = trial.MATCHED+[t for group in trial.TRIPLES for t in group]+[PACKET]
        splits = [("training",TRIPLES),("evaluation",trial.TRIPLES)]
    elif (directory/"matched_ops.json").exists():
        from experiments.audit_down_qualification import audit_centered
        from experiments.collect_centered import TASKS as centered_tasks
        from experiments import down_centered
        labels,audit,tasks = ("base","matched_ops","centered"),audit_centered,centered_tasks
        splits = [("training",TRIPLES),("evaluation",down_centered.TRIPLES)]
    a,b = [json.loads((directory/(name+".json")).read_text()) for name in labels[1:]]
    audit(a,b)
    records = json.loads((directory/filename).read_text())
    if labels[-1] in ("assignment","margin","divergence","paths","generated") and records.get("norms")!=[a["update_norm"],b["update_norm"]]:
        raise ValueError("independent update norms differ")
    names = ["base",a["evidence"]["digest"],b["evidence"]["digest"]]
    ids = q.encode(build/"slie",model,tasks)
    prefixes,operators = inputs(ids,tasks)
    if records["names"]!=names or records["operators"]!=operators:
        raise ValueError("wrong versions or operator IDs")
    shared = parse(records["shared"],names,prefixes,operators,False)
    if shared!=parse(records["separate"],names,prefixes,operators,True):
        raise ValueError("choice scores differ from independent prefixes")
    full = split("\n".join(records["canonical"]),names,
                 [len(ids[q.prompt(t)]) for t in tasks],
                 [ids[q.prompt(t)+q.canonical(t)] for t in tasks])
    result = {}
    for label,name,source in zip(labels,names,(a["before"],a["after"],b["after"]),strict=True):
        drift = verify_trial(source,tasks,ids,shared[name],full[name])
        report = {}
        for index,(part,groups) in enumerate(splits):
            def select(version):
                rows = shared[version]
                return rows[24*index:24*(index+1)]+[rows[-1]]
            summary = summarize(select(name),operators,groups)
            if label!="base":
                baseline = result["base"][part] if len(splits)>1 else result["base"]
                summary["margin_transitions"] = margin_transitions(baseline,summary)
                summary["change"] = decompose(select("base"),select(name),groups)
                summary["three_way_ablation"] = ablate(select("base"),select(name),
                                                       summary["change"]["groups"],groups)
            report[part] = summary
        result[label] = report if len(splits)>1 else report["evaluation"]
        result[label]["boundary_drift"] = drift
    return result


if __name__=="__main__":
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
