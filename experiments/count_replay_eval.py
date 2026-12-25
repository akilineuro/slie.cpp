"""Measure lower-bound replay against omission, including two recurrent development misses."""
import csv
import json
import math
import subprocess
import sys

from count_replay import ROOT, ARMS, PARENT, build, validate, r, fit, check, serialize, previous
from paired_asymmetric_eval import CLI, generate, panel, DEST, transfer, range_checks, screen

PROBES = ((71,4),(85,2))


def decisions_for(bodies,prompts,answers):
    for arm in ARMS:
        lines = bodies[arm].splitlines(keepends=True)
        check(len(lines)==59 and len(prompts)==len(answers)==16,"panel size")
        for i,(p,a) in enumerate(zip(prompts,answers,strict=True)):
            n = len(p)
            first = 2+i%2
            end = 6 if i%2 else 4
            guard = first if arm=="protected" else 2
            check(len(a)==(6 if i%2 else 8) and lines[43+i]==serialize(
                ["span-at",n,n+first,*p,*a[:end]]),"target boundaries")
            check(lines[19+i]==serialize(["keep-at-int4",n,n,*p,*a[:guard-1]]),"leading replay")
            if not i%2:
                check(lines[35+i//2]==serialize(["keep-at-int4",n,n+4,*p,*a[:-1]]),"suffix replay")
    return [(i,j,2+i%2<=j<(6 if i%2 else 4),[len(p),*p,*a[:j+1],int(token==0)])
            for i,(p,a) in enumerate(zip(prompts,answers,strict=True)) for j,token in enumerate(a)]


def score_rows(path,rows,paths,banks,run):
    names = {p.read_bytes()[-32:].hex():name for name,p in paths.items()}
    check(len(names)==len(paths),"duplicate artifact")
    if run:
        raw = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal","int4","2048",*paths.values()],
              input=b"".join(serialize(v) for _,_,_,v in rows),timeout=300)
        with path.open("xb") as f:
            f.write(raw)
    scores = {name:{} for name in paths}
    with path.open() as f:
        for rec in csv.DictReader(f,delimiter="\t"):
            if rec["adapter"]=="base":
                continue
            name = names[rec["adapter"]]
            k = int(rec["row"])
            check(0<=k<len(rows) and k not in scores[name],"row")
            i,j,train,v = rows[k]
            winner,rank = int(rec["predicted"]),int(rec["rank"])
            nll,gap = float(rec["nll"]),float(rec["reference_gap"])
            check(int(rec["position"])==v[0]+j and int(rec["target"])==v[-2]
                  and int(rec["reference"])==v[-1] and 1<=rank and (rank==1)==(winner==v[-2])
                  and math.isfinite(gap) and 0<=nll<math.inf,"scores")
            direct = [x[0] for x in banks[name][i]]
            if direct[:j]==v[1+v[0]:-2]:
                check(j<len(direct) and direct[j]==winner,"greedy mismatch")
            if name=="parent" and not train:
                check(rank==1,"parent decision")
            scores[name][k] = (rank,nll,gap)
    check(all(len(v)==len(rows) for v in scores.values()),"coverage")
    return scores


def grade(spec,banks):
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
        {x[0] for bank in banks.values() for row in bank for x in row})
    grades,extras,lines,rules = {},{},{},{}
    for name,bank in banks.items():
        grades[name],extras[name],lines[name] = [],[],[]
        for i,(task,n,row) in enumerate(zip(spec["tasks"],spec["lengths"],bank,strict=True)):
            line = transfer.line(row,pieces,n)
            lines[name].append(line)
            key = tuple(task[:4])
            if key not in rules:
                rules[key] = transfer.specification(task)[1:]
            def verify(fn):
                left,right = [fn(*task[2:4],line,rule,limit=64) for rule in rules[key]]
                check(left==right,"specifications")
                return left.status
            status = verify(transfer.verify)
            grades[name].append(status)
            if status=="unsupported" and verify(range_checks.verify)=="pass":
                extras[name].append(i)
    return grades,extras,lines


def evaluate(run):
    plan,bodies = build()
    info = {a:validate(plan,a) for a in ARMS}
    full = panel()
    check(r.read(DEST/"parent/plan.json")==dict(full,adapter=r.t.digest(PARENT)),"parent")
    ids = sum(full["pairs"],[])+list(range(1312,1440))
    tasks = [full["tasks"][i] for i in ids]
    spec = dict(full,tasks=tasks,lengths=[full["lengths"][i] for i in ids])
    prompts = fit.encode([full["prefix"]+t[-1] for t in tasks[:16]])
    refs = [transfer.specification(t)[0].decode() for t in tasks[:16]]
    answers = fit.encode([v if i%2 else v.replace("[:","[0:",1) for i,v in enumerate(refs)])
    rows = decisions_for(bodies,prompts,answers)
    paths = dict(parent=PARENT,**{a:ROOT/a/"child.slie" for a in ARMS})
    parent = r.read(fit.BASE/"int4.json")
    banks = dict(parent=[parent[i] for i in ids[:16]]+r.read(DEST/"parent/int4-fresh.json"))
    sources = [__file__,CLI,*paths.values(),DEST/"parent/int4-fresh.json",fit.BASE/"int4.json",
               previous.ROOT/"answers.json",previous.ROOT/"child.slie"]
    manifest = dict(spec=spec,inputs={str(p):r.t.digest(p) for p in sources})
    if run:
        with (ROOT/"eval.json").open("x") as f:
            json.dump(manifest,f)
    check(r.read(ROOT/"eval.json")==manifest,"evaluation manifest")
    for a in ARMS:
        dest = ROOT/a/"answers.json"
        if run:
            with dest.open("x") as f:
                json.dump(dict(adapter=info[a]["adapter_id"],bank=generate(paths[a],spec)),f)
        record = r.read(dest)
        check(record["adapter"]==info[a]["adapter_id"],"adapter mismatch")
        banks[a] = record["bank"]
    scores = score_rows(ROOT/"training.tsv",rows,paths,banks,run)
    prior = r.read(previous.ROOT/"answers.json")
    check(prior["manifest"]["panel"]==spec and
          prior["manifest"]["inputs"][str(previous.ROOT/"child.slie")]==r.t.digest(previous.ROOT/"child.slie"),
          "prior panel")
    banks["asymmetric"] = prior["bank"]
    paths["asymmetric"] = previous.ROOT/"child.slie"
    probe_rows = []
    for (i,j),p in zip(PROBES,fit.encode([spec["prefix"]+tasks[i][-1] for i,_ in PROBES]),strict=True):
        gold = [t[0] for t in banks["parent"][i]]
        bad = [t[0] for t in banks["asymmetric"][i]]
        check(gold[:j]==bad[:j] and gold[j]!=bad[j]==15,"expected zero error")
        probe_rows.append((i,j,False,[len(p),*p,*gold[:j+1],bad[j]]))
    probes = score_rows(ROOT/"probes.tsv",probe_rows,paths,banks,run)
    grades,extras,lines = grade(spec,banks)
    report = {}
    for name in paths:
        result = screen(grades["parent"],grades[name],extras["parent"],extras[name])
        result["correct_dev"] = grades[name][16:].count("pass")
        result["probes"] = [(i,probes[name][k][0],probes[name][k][2],grades[name][i])
                             for k,(i,_) in enumerate(PROBES)]
        if name in scores:
            table = scores[name]
            losses = [table[k][1] for k,d in enumerate(rows) if d[2]]
            mean = math.fsum(losses)/len(losses)
            expected = ([v["initial_nll"] for v in info.values()] if name=="parent"
                        else [info[name]["training_nll"]])
            check(len(losses)==40 and all(abs(mean-float(v))<.001 for v in expected),"loss")
            result["nll"] = mean
            result["remove"] = [sum(table[k][0]==1 for k,(i,j,_,_) in enumerate(rows)
                                    if i%2 and j==pos) for pos in range(6)]
        report[name] = result
    report["changed_by_replay"] = [i for i in range(144) if lines["protected"][i]!=lines["omitted"][i]]
    return report


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    result = evaluate(sys.argv[1]=="run")
    dest = ROOT/"report.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(result,f)
    check(r.read(dest)==json.loads(json.dumps(result)),"report mismatch")
    for name,row in result.items():
        print(name,row)
