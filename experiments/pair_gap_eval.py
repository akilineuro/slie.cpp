"""Verify paired loss from separate Metal logits, then grade unconstrained completions."""
import csv
import json
import math
import subprocess
import sys

from pair_gap_fit import ROOT, PARENT, build, validate, r, fit, check, prior
from paired_asymmetric_eval import align, verify_scores, screen, CLI, generate, panel, transfer, DEST
from count_replay_eval import grade, serialize


def penalty(left,right):
    check(math.isfinite(left) and math.isfinite(right),"nonfinite logit difference")
    deficit = 2-(left-right)/2
    return (
        2*max(0,deficit)+2*math.log1p(math.exp(-abs(deficit)))+
        .5*(math.sqrt(1+((left+right)/2)**2)-1))


def objective(path,adapter,expected):
    with path.open() as f:
        rows = [rec for rec in csv.DictReader(f,delimiter="\t") if rec["adapter"]==adapter]
    check(len(rows)==112 and [int(v["row"]) for v in rows]==list(range(112)),"score order")
    loss,gaps = [],[]
    for i in range(8):
        base = 14*i
        a,b = rows[base+2],rows[base+10]
        check(a["target"]==b["reference"] and a["reference"]==b["target"],"choice orientation")
        gaps.append((float(a["reference_gap"]),-float(b["reference_gap"])))
        loss.extend(float(rows[base+j]["nll"]) for j in (2,3,10,11,12,13))
    value = (math.fsum(loss)+math.fsum(penalty(a,b) for a,b in gaps))/48
    check(abs(value-expected)<.001,"objective disagreement")
    return dict(value=value,error=abs(value-expected),split=sum(a>0>b for a,b in gaps),
                contrast=math.fsum(a-b for a,b in gaps)/8,bias=math.fsum(a+b for a,b in gaps)/16)


def evaluate(run):
    plan,body = build()
    info = validate(plan)
    full = panel()
    ids = sum(full["pairs"],[])+list(range(1312,1440))
    tasks = [full["tasks"][i] for i in ids]
    spec = dict(full,tasks=tasks,lengths=[full["lengths"][i] for i in ids])
    control = r.read(prior.ROOT/"answers.json")
    check(control["manifest"]["panel"]==spec and r.read(DEST/"parent/plan.json")==dict(
          full,adapter=r.t.digest(PARENT)),"panel")
    prompts = fit.encode([spec["prefix"]+t[-1] for t in tasks[:16]])
    refs = [transfer.specification(t)[0].decode() for t in tasks[:16]]
    answers = fit.encode([v if i%2 else v.replace("[:","[0:",1) for i,v in enumerate(refs)])
    decisions = align(body,prompts,answers)
    for i,j,_,v in decisions:
        if j==2:
            v[-1] = answers[i^1][2]
    child = ROOT/"child.slie"
    paths = [__file__,child,CLI,prior.ROOT/"answers.json",fit.BASE/"int4.json",DEST/"parent/int4-fresh.json"]
    manifest = dict(panel=spec,inputs={str(p):r.t.digest(p) for p in paths})
    dest,tsv = ROOT/"answers.json",ROOT/"scores.tsv"
    if run:
        check(not dest.exists() and not tsv.exists(),"existing traces")
        bank = generate(child,spec)
        raw = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal","int4","2048",PARENT,child],
              input=b"".join(serialize(v) for _,_,_,v in decisions),timeout=300)
        with tsv.open("xb") as f:
            f.write(raw)
        with dest.open("x") as f:
            json.dump(dict(manifest=manifest,bank=bank),f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"trace inputs")
    parent = r.read(fit.BASE/"int4.json")
    banks = dict(parent=[parent[i] for i in ids[:16]]+r.read(DEST/"parent/int4-fresh.json"),
                 child=saved["bank"])
    scores = verify_scores(decisions,banks,info,tsv)
    for name in banks:
        before = name=="parent"
        scores[name]["paired"] = objective(tsv,info["parent_id" if before else "adapter_id"],
                                          float(info["initial_objective" if before else "objective"]))
    banks["control"] = control["bank"]
    grades,extras,lines = grade(spec,banks)
    results = {}
    for name in ("control","child"):
        report = screen(grades["parent"],grades[name],extras["parent"],extras[name])
        if name=="control":
            original = r.read(prior.ROOT/"report.json")
            check(all(original[k]==v for k,v in report.items()),"original control mismatch")
        results[name] = dict(report,development=grades[name][16:].count("pass"))
    return dict(scores=scores,results=results,changed=[i for i in range(144)
                if lines["child"][i]!=lines["control"][i]])


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    data = evaluate(sys.argv[1]=="run")
    dest = ROOT/"report.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(data,f)
    check(r.read(dest)==data,"evaluation mismatch")
    print(json.dumps(data))
