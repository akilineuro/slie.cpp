"""Recheck mask selection and conditional code writing without granting release authority."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.intent_eval import (q,OPS,ALL,TRAIN,BANKS,check,code_task,choose,validate,
    encode,load_candidate,writer_tasks,audit_answers)
from experiments.intent_trial import records
from experiments.analyze_divergence import compare_rows


def correct(task,answer):
    result = q.semantic_hit(task,answer)
    verdict = check(task,bytes.fromhex(answer["raw"]))
    if result and verdict.status!="equivalent":
        raise ValueError("inconsistent code verification")
    return result


def validate_score(row,ops):
    if (set(row)!={*OPS,"prediction"} or type(row["prediction"]) is not int
            or not 0<=row["prediction"]<2**32):
        raise ValueError("invalid winner")
    op = choose(row)
    if (math.fsum(math.exp(-row[k]) for k in OPS)>1+1e-10
            or row["prediction"] in ops.values() and row["prediction"]!=ops[op]):
        raise ValueError("inconsistent probability or winner")
    return op


def compare_scores(left,right,ops):
    changes = Counter()
    errors = []
    for a,b in zip(left,right,strict=True):
        changes["choices"] += validate_score(a,ops)!=validate_score(b,ops)
        changes["winners"] += a["prediction"]!=b["prediction"]
        errors.extend(abs(a[k]-b[k]) for k in OPS)
    return dict(changes,scores=len(errors),max_error=max(errors))


def changes(before,after):
    pairs = list(zip(before,after,strict=True))
    return dict(wins=sum(b and not a for a,b in pairs),losses=sum(a and not b for a,b in pairs))


def summarize(tasks,rows,direct,writer,ops):
    hits = {key:[] for key in ("direct","oracle","base","fit")}
    selected = {"base":[],"fit":[]}
    counts = {key:Counter() for key in selected}
    gains = []
    for t in tasks:
        p = q.prompt(t)
        hits["direct"].append(correct(t,direct[p]))
        oracle = code_task(t[1:4],t[0])
        hits["oracle"].append(correct(t,writer[q.prompt(oracle)]))
        for key in selected:
            item = rows[key][p]
            choice = choose(item)
            request = code_task(t[1:4],choice)
            answer = writer[q.prompt(request)]
            hit = correct(t,answer)
            selected[key].append(choice==t[0])
            hits[key].append(hit)
            counts[key]["unconstrained"] += item["prediction"]==ops[t[0]]
            counts[key]["outside"] += item["prediction"] not in ops.values()
            counts[key]["selected"] += choice==t[0]
            counts[key]["implemented_selection"] += correct(request,answer)
            counts[key]["joint"] += hit and choice==t[0]
            counts[key]["code"] += hit
        gains.append(rows["base"][p][t[0]]-rows["fit"][p][t[0]])
    report = dict(count=len(tasks),direct=sum(hits["direct"]),oracle=sum(hits["oracle"]),
                  selector_gain=math.fsum(gains)/len(tasks),
                  selection=changes(*selected.values()),code=changes(hits["base"],hits["fit"]),
                  versus_direct=changes(hits["direct"],hits["fit"]))
    for key in selected:
        counts[key]["complete_groups"] = sum(all(hits[key][i:i+3]) for i in range(0,len(tasks),3))
        report[key] = dict(counts[key])
    return report


def gates(report):
    result = {}
    for name,stats in report.items():
        transition = stats["code"]
        passed = not transition["losses"] and not stats["selection"]["losses"]
        if name=="retention":
            passed &= stats["selector_gain"]>=-.02
        else:
            passed &= transition["wins"]>0 and stats["selection"]["wins"]>0
            if name!="training":
                passed &= stats["selector_gain"]>=.01
        result[name] = passed
    return result


def audit(build,model,out):
    validate()
    cli = build/"slie"
    def read(name):
        return json.loads((out/(name+".json")).read_text())
    one,four = read("1"),read("4")
    n = audit_answers(cli,model,[r[part] for r in (one,four) for part in ("writer","direct")])
    for name,tasks in (("writer",writer_tasks()),("direct",ALL)):
        if compare_rows(tasks,one[name],four[name])["changes"]:
            raise ValueError("unreproducible code")
    fit = read("fit")
    candidate = load_candidate(out)
    prefixes,ops = encode(cli,model,ALL)
    if fit["ops"]!=ops or fit["repeat"]!=fit["first"]:
        raise ValueError("wrong selection recipe")
    labels,guards = records(prefixes[:len(TRAIN)],ops,fit["first"],fit["repeat"],1e10)
    if (fit["targets"],fit["guards"])!=(len(labels),len(guards)):
        raise ValueError("wrong fit counts")
    result = dict(verified=n,digest=candidate.digest,release=False)
    backend = {}
    for device in ("metal","cpu"):
        data = read(device)
        if data["ops"]!=ops or set(data["rows"])!={"base",candidate.digest}:
            raise ValueError("unexpected comparison identity")
        versions = {"base":data["rows"]["base"],"fit":data["rows"][candidate.digest]}
        for x in versions.values():
            for r in x:
                validate_score(r,ops)
        backend[device] = versions
        rows = {key:dict(zip(map(q.prompt,ALL),v,strict=True)) for key,v in versions.items()}
        report = {k:summarize(tasks,rows,one["direct"],one["writer"],ops) for k,tasks in BANKS.items()}
        result[device] = dict(report=report,checks=gates(report))
    result["before_fit"] = compare_scores(fit["first"],backend["metal"]["base"][:len(TRAIN)],ops)
    if (result["before_fit"]["choices"] or result["before_fit"]["max_error"]>.005):
        raise ValueError("changed training decisions")
    result["cross_backend"] = {key:compare_scores(backend["cpu"][key],backend["metal"][key],ops)
                               for key in ("base","fit")}
    if any(v["choices"] or v["max_error"]>.005 for v in result["cross_backend"].values()):
        raise ValueError("selection changed across backends")
    result["selection_checks_passed"] = all(all(result[d]["checks"].values()) for d in backend)
    result["direct_losses"] = sum(r["versus_direct"]["losses"]
                                  for k,r in result["metal"]["report"].items() if k!="training")
    return result


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
