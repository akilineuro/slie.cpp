"""Reconcile asymmetric supervision, replay and direct Metal generation."""
import csv
import json
import math
import subprocess
import sys

from paired_asymmetric import ROOT, PARENT, build, validate, r, fit, check, serialize
from paired_start_eval import generate, panel, DEST, pair_report, range_checks, transfer
from zero_scores import CLI


def align(body, prompts, answers):
    lines = body.splitlines(keepends=True)
    check(len(prompts)==len(answers)==16 and len(lines)==59,"panel size")
    decisions = []
    for i,(p,a) in enumerate(zip(prompts,answers,strict=True)):
        n = len(p)
        width = 4 if i%2 else 2
        check(len(a)==(6 if i%2 else 8) and lines[43+i]==serialize(
              ["span-at",n,n+2,*p,*a[:2+width]]),"teacher")
        check(lines[19+i]==serialize(["keep-at-int4",n,n,*p,a[0]]),"leading replay")
        if not i%2:
            check(lines[35+i//2]==serialize(["keep-at-int4",n,n+4,*p,*a[:-1]]),"suffix replay")
        for j,token in enumerate(a):
            decisions.append((i,j,2<=j<2+width,[n,*p,*a[:j+1],int(token==0)]))
    return decisions


def verify_scores(decisions, banks, info, path):
    adapters = {PARENT.read_bytes()[-32:].hex():"parent",info["adapter_id"]:"child"}
    scores = {name:{} for name in banks}
    with path.open() as f:
        for rec in csv.DictReader(f,delimiter="\t"):
            if rec["adapter"]=="base":
                continue
            name = adapters[rec["adapter"]]
            k = int(rec["row"])
            check(0<=k<len(decisions) and k not in scores[name],"index")
            i,j,_,v = decisions[k]
            winner,target = int(rec["predicted"]),int(rec["target"])
            check(target==v[-2] and int(rec["position"])==v[0]+j and int(rec["reference"])==v[-1]
                  and (winner==target)==(int(rec["rank"])==1) and 0<=float(rec["nll"])<math.inf,"score")
            actual = [t[0] for t in banks[name][i]]
            if actual[:j]==v[1+v[0]:-2]:
                check(actual[j]==winner,"greedy")
            if name=="parent" and not decisions[k][2]:
                check(winner==target,"unverified guard")
            scores[name][k] = (winner==target,float(rec["nll"]))
    result = {}
    for name,table in scores.items():
        check(len(table)==112,"decisions")
        losses = [table[k][1] for k,d in enumerate(decisions) if d[2]]
        expected = float(info["initial_nll" if name=="parent" else "training_nll"])
        error = abs(math.fsum(losses)/len(losses)-expected)
        check(len(losses)==48 and error<.001,"mean loss")
        counts = [[sum(table[k][0] for k,(i,j,_,_) in enumerate(decisions) if i%2==side and j==pos)
                   for pos in range(length)] for side,length in enumerate((8,6))]
        result[name] = dict(error=error,correct=counts)
    return result


def screen(a,b,extra_a,extra_b):
    check(len(a)==len(b)==144,"grading coverage")
    summary = {}
    for label,lo,hi in (("training",0,16),("original",16,80),("paraphrase",80,144)):
        report = pair_report(a,b,[(i,i+1) for i in range(lo,hi,2)])
        summary[label] = dict(report,keep=b[lo:hi:2].count("pass"),remove=b[lo+1:hi:2].count("pass"))
    lost = [i for i in extra_a if b[i]!="pass" and i not in extra_b]
    passed = not lost and summary["training"]["after"]==8 and not any(
        rec["individual_losses"] for rec in summary.values())
    gains = [i for i in range(16,144) if a[i]!="pass" and b[i]=="pass"]
    losses = [i for i in range(16,144) if a[i]=="pass" and b[i]!="pass"]
    return dict(results=summary,extra_losses=lost,passed=passed,gains=gains,losses=losses)


def evaluate(run):
    plan,body = build()
    info = validate(plan)
    spec = panel()
    check(r.read(DEST/"parent/plan.json")==dict(spec,adapter=r.t.digest(PARENT)),"parent panel")
    ids = sum(spec["pairs"],[])+list(range(1312,1440))
    tasks = [spec["tasks"][i] for i in ids]
    selected = dict(spec,tasks=tasks,lengths=[spec["lengths"][i] for i in ids])
    prompts = fit.encode([spec["prefix"]+t[-1] for t in tasks[:16]])
    references = [transfer.specification(t)[0].decode() for t in tasks[:16]]
    # The verified keep teacher explicitly spells the zero lower bound.
    answers = fit.encode([line if i%2 else line.replace("[:","[0:",1)
                          for i,line in enumerate(references)])
    decisions = align(body,prompts,answers)
    child = ROOT/"child.slie"
    manifest = dict(panel=selected,inputs={str(p):r.t.digest(p) for p in
                    (child,__file__,CLI,DEST/"parent/int4-fresh.json",fit.BASE/"int4.json")})
    dest,tsv = ROOT/"answers.json",ROOT/"scores.tsv"
    if run:
        check(not dest.exists() and not tsv.exists(),"existing traces")
        bank = generate(child,selected)
        raw = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal","int4","2048",PARENT,child],
                input=b"".join(serialize(v) for _,_,_,v in decisions),timeout=300)
        with tsv.open("xb") as f:
            f.write(raw)
        with dest.open("x") as f:
            json.dump(dict(manifest=manifest,bank=bank),f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"generation inputs")
    parent = r.read(fit.BASE/"int4.json")
    banks = dict(parent=[parent[i] for i in ids[:16]]+r.read(DEST/"parent/int4-fresh.json"),
                 child=saved["bank"])
    scores = verify_scores(decisions,banks,info,tsv)
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
        {x[0] for bank in banks.values() for row in bank for x in row})
    grades,extras = {},{}
    for name,bank in banks.items():
        grades[name],extras[name] = [],[]
        for i,(task,n,row) in enumerate(zip(tasks,selected["lengths"],bank,strict=True)):
            line = transfer.line(row,pieces,n)
            rules = transfer.specification(task)[1:]
            def grade(fn):
                left,right = [fn(*task[2:4],line,rule,limit=64) for rule in rules]
                check(left==right,"specifications")
                return left.status
            status = grade(transfer.verify)
            grades[name].append(status)
            if status=="unsupported" and grade(range_checks.verify)=="pass":
                extras[name].append(i)
    return dict(scores=scores,**screen(grades["parent"],grades["child"],extras["parent"],extras["child"]))


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(json.dumps(evaluate(sys.argv[1]=="run")))
