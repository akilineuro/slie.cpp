"""Metal logit lens and paired lower-bound gaps at a shared answer prefix."""
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from count_replay import ROOT as SOURCE, ARMS, PARENT, r, check, fit, previous, serialize
from zero_scores import CLI

ROOT = Path("runs/layer-gap-01")
LENS = Path("build-lens/slie")
PATHS = dict(parent=PARENT,asymmetric=previous.ROOT/"child.slie",
             **{a:SOURCE/a/"child.slie" for a in ARMS})
STAGES = [(0,"embedding")]+[(d,k) for d in range(1,25) for k in ("attention","ffn")]+[(24,"final")]


def inputs():
    spec = r.read(SOURCE/"eval.json")["spec"]
    # One original and one paraphrase for each of four variable pairs.
    ids = list(range(16))+[i+j for i in (16,34,52,70,80,98,116,134) for j in (0,1)]
    tasks = [spec["tasks"][i] for i in ids]
    prompts = fit.encode([spec["prefix"]+t[-1] for t in tasks])
    answers = fit.encode([f" {t[2]}[{t[3]}::{t[1]}]\n" for t in tasks])
    keeps = fit.encode([f" {t[2]}[0:{t[3]}:{t[1]}]\n" for t in tasks])
    counts = fit.encode([t[3] for t in tasks])
    rows = []
    for i,(p,a,k) in enumerate(zip(prompts,answers,keeps,strict=True)):
        check(tasks[i][0]==("drop" if i%2 else "head") and tasks[i][1:4]==tasks[i^1][1:4]
              and len(p)==spec["lengths"][ids[i]] and p[:2048]==prompts[0][:2048],"panel")
        # The tokenizer merges "[b" in entries[budget. Force the same
        # verified prefix through "[" for both instructions and encode the count separately.
        check(len(counts[i])==1 and k[1:3]==[58,15] and counts[i]!=[15],"choices")
        if i<16:
            check(a[:2]==k[:2] and a[2:3]==counts[i],"training prefix")
        rows.append([len(p),*p,*k[:2],15,*counts[i]])
    paths = [__file__,LENS,CLI,r.MODEL,SOURCE/"eval.json",SOURCE/"training.tsv",*PATHS.values()]
    return dict(ids=ids,inputs={str(p):r.t.digest(p) for p in paths}),rows


def trace(path,rows):
    table = []
    with path.open() as f:
        reader = csv.DictReader(f,delimiter="\t")
        for i,row in enumerate(rows):
            scores = []
            for d,stage in STAGES:
                rec = next(reader,None)
                check(rec and int(rec["row"])==i and int(rec["position"])==row[0]+2
                      and (int(rec["block"]),rec["stage"])==(d,stage)
                      and [int(rec["left_id"]),int(rec["right_id"])]==row[-2:],"trace alignment")
                a,b,gap = (float(rec[k]) for k in ("left","right","gap"))
                check(math.isfinite(gap) and a-b==gap,"nonfinite or incorrect gap")
                scores.append((a,b))
            table.append(scores)
        check(next(reader,None) is None,"extra trace")
    return table


def summarize(gaps):
    check(len(gaps)>0 and len(gaps)%2==0 and all(math.isfinite(x) for x in gaps),"paired gaps")
    pairs = list(zip(gaps[::2],gaps[1::2],strict=True))
    return dict(ordered=sum(a>b for a,b in pairs),split=sum(a>0>b for a,b in pairs),
                zero=sum(a>0 and b>0 for a,b in pairs),count=sum(a<0 and b<0 for a,b in pairs),
                contrast=statistics.mean(a-b for a,b in pairs),bias=statistics.mean(gaps))


def evaluate(run):
    plan,rows = inputs()
    payload = b"".join(serialize(v) for v in rows)
    if run:
        with (ROOT/"plan.json").open("x") as f:
            json.dump(plan,f)
    check(r.read(ROOT/"plan.json")==plan,"inputs changed")
    def execute(name,args):
        path = ROOT/name
        if run:
            raw = subprocess.check_output(args,input=payload,timeout=300)
            with path.open("xb") as f:
                f.write(raw)
        return path
    scores = execute("margins.tsv",[CLI,"margins-down",r.MODEL,"metal","int4","2048",*PATHS.values()])
    versions = {p.read_bytes()[-32:].hex():name for name,p in PATHS.items()}
    versions["base"]="base"
    gaps = {name:[] for name in versions.values()}
    with (SOURCE/"training.tsv").open() as f:
        old = {(v["adapter"],int(v["row"])):v for v in csv.DictReader(f,delimiter="\t")}
    with scores.open() as f:
        for v in csv.DictReader(f,delimiter="\t"):
            name = versions[v["adapter"]]
            i = int(v["row"])
            check(i==len(gaps[name]) and i<len(rows) and int(v["position"])==rows[i][0]+2
                  and [int(v["target"]),int(v["reference"])]==rows[i][-2:],"margin inputs")
            gaps[name].append(float(v["reference_gap"]))
            if i<16 and name!="asymmetric":
                other = old[v["adapter"],14*(i//2)+8*(i%2)+2]
                check(v["predicted"]==other["predicted"] and v["position"]==other["position"]
                      and (i%2 or v["nll"]==other["nll"]),"prior disagreement")
    check(all(len(g)==len(rows) for g in gaps.values()),"margin coverage")
    base = trace(execute("base.tsv",[LENS,"trace-choices",r.MODEL,"int4","2048"]),rows)
    adapted = trace(execute("protected.tsv",[LENS,"trace-choices",r.MODEL,"int4","2048",PATHS["protected"]]),rows)
    for i,(a,b) in enumerate(zip(base,adapted,strict=True)):
        check(a[:-1]==b[:-1] and a[-1]==a[-2],"residual mismatch")
        for name,table in (("base",a),("protected",b)):
            check(table[-1][0]-table[-1][1]==gaps[name][i],"final gap mismatch")
    results = {}
    for scenario,s in (("training",slice(0,16)),("development",slice(16,32))):
        stages = {f"{d}-{stage}":summarize([v[k][0]-v[k][1] for v in base[s]])
                  for k,(d,stage) in enumerate(STAGES[:-1])}
        results[scenario] = dict(stages=stages,versions={name:summarize(g[s]) for name,g in gaps.items()})
    return results


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    result = evaluate(sys.argv[1]=="run")
    dest = ROOT/"results.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(result,f)
    check(r.read(dest)==result,"results changed")
    for label,report in result.items():
        print(label,report["versions"])
