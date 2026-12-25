"""Check block 21 on the remaining development pairs, split by wording."""
import csv
import json
import math
import subprocess
import sys

from count_layers import ROOT, SOURCE, LENS, CLI, fit, r, check, serialize, trace, summarize, STAGES

STUDY = ("21-ffn","23-attention","24-ffn")


def selection(sample):
    check(len(sample)==32 and sample[:16]==list(range(16)) and
          len(set(sample))==32 and all(16<=i<144 for i in sample[16:]) and
          all(i%2==0 and j==i+1 for i,j in zip(sample[::2],sample[1::2])),"paired selection")
    groups = [[i for i in range(start,start+64) if i not in sample] for start in (16,80)]
    check(list(map(len,groups))==[56,56],"wording balance")
    return groups


def evaluate(run):
    source = r.read(ROOT/"plan.json")
    check(all(r.t.digest(k)==v for k,v in source["inputs"].items()),"changed inputs")
    groups = selection(source["ids"])
    plan = dict(source=source,groups=groups,stages=list(STUDY),script=r.t.digest(__file__))
    if run:
        with (ROOT/"check-plan.json").open("x") as f:
            json.dump(plan,f)
    check(r.read(ROOT/"check-plan.json")==plan,"manifest")
    spec = r.read(SOURCE/"eval.json")["spec"]
    result = {}
    for name,indices in zip(("original","paraphrase"),groups,strict=True):
        tasks = [spec["tasks"][i] for i in indices]
        prompts = fit.encode([spec["prefix"]+t[-1] for t in tasks])
        starts = fit.encode([f" {t[2]}[" for t in tasks])
        counts = fit.encode([t[3] for t in tasks])
        rows = []
        for j,(p,s,c) in enumerate(zip(prompts,starts,counts,strict=True)):
            check(tasks[j][0]==("drop" if j%2 else "head") and tasks[j][1:4]==tasks[j^1][1:4]
                  and len(p)==spec["lengths"][indices[j]] and len(s)==2 and s[-1]==58
                  and len(c)==1 and c!=[15],"alignment")
            rows.append([len(p),*p,*s,15,*c])
        payload = b"".join(serialize(row) for row in rows)
        paths = [ROOT/f"{name}-{kind}.tsv" for kind in ("trace","check")]
        if run:
            for path,cmd in zip(paths,([LENS,"trace-choices",r.MODEL],[CLI,"margins-down",r.MODEL,"metal"]),strict=True):
                raw = subprocess.check_output([*cmd,"int4","2048"],input=payload,timeout=300)
                with path.open("xb") as f:
                    f.write(raw)
        table = trace(paths[0],rows)
        with paths[1].open() as f:
            for i,(row,rec) in enumerate(zip(rows,csv.DictReader(f,delimiter="\t"),strict=True)):
                a,b = table[i][-1]
                check(rec["adapter"]=="base" and int(rec["row"])==i and int(rec["position"])==row[0]+2
                      and [int(rec["target"]),int(rec["reference"])]==row[-2:]
                      and (a,b)==table[i][-2] and a-b==float(rec["reference_gap"]),"reference")
        result[name] = {f"{d}-{stage}":summarize([v[k][0]-v[k][1] for v in table])
                        for k,(d,stage) in enumerate(STAGES) if f"{d}-{stage}" in STUDY}
    return result


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    data = evaluate(sys.argv[1]=="run")
    dest = ROOT/"check.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(data,f)
    check(r.read(dest)==data,"check summary")
    print(data)
