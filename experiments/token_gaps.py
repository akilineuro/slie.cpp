"""Measure first divergent tokens at equal prefixes for all repairs and new losses."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

from cumulative_transfer import fit,prior,TARGET,PATHS,OUT,r,encode,check

ROOT = Path("runs/token-gap-01")
CLI = Path("build-cpu-reuse/slie")
CONFIGS = ("metal-fp32","metal-int8","metal-int4","cpu-fp32","cpu-int8","cpu-int4")
REPORT = OUT/"report.jsonl"


def prepare():
    spec = r.read(TARGET/"child"/"plan.json")
    plan = r.read(OUT/"plan.json")
    fit.validate(plan)
    check(spec["adapter"]==r.t.digest(PATHS["child"]),"child")
    paths = [CLI,__file__,REPORT,OUT/"plan.json",r.MODEL,TARGET/"child"/"plan.json",*PATHS.values()]
    cases = []
    reports = list(map(json.loads,REPORT.read_text().splitlines()))
    for fmt,d in zip(spec["formats"],reports,strict=True):
        check(fmt==d["format"],"precision")
        a,b = [prior.load(fmt,k) for k in ("contrast","full")]
        b += r.read(TARGET/"full"/f"{fmt}-fresh.json")
        c = sum((r.read(TARGET/"child"/f"{fmt}-{k}.json") for k in
                 ("transfer","history","confirmation","wording","extract","fresh")),[])
        check(len(b)==len(c)==1312,"coverage")
        missed = d["results"]["historical"]["missing_repairs"]
        for role,ids in (("repair",plan["groups"][fmt]["repairs"]),("loss",d["results"]["overall"]["losses"])):
            for i in ids:
                good,bad = (a[i],b[i]) if role=="repair" else (b[i],c[i])
                j = prior.first_change(good,bad)-1
                check(c[i][:j]==b[i][:j],"child prefix changed")
                check((d["grades"]["full"][i]=="pass")==(role=="loss") and
                      (d["grades"]["child"][i]=="pass")==(role=="repair" and i not in missed),"verdict")
                cases.append(dict(fmt=fmt,i=i,role=role,solved=d["grades"]["child"][i]=="pass",
                                  prompt=spec["lengths"][i],history=[x[0] for x in good[:j]],
                                  target=good[j][0],reference=bad[j][0],full=b[i][j][0],child=c[i][j][0]))
    check(len(cases)==21,"cases")
    prefix, = encode([spec["prefix"]])
    prompts = encode([spec["prefix"]+spec["tasks"][x["i"]][-1] for x in cases])
    lines = []
    for case,p in zip(cases,prompts,strict=True):
        check(len(prefix)==2048 and p[:2048]==prefix and len(p)==case["prompt"],"prompt")
        lines.append([len(p),*p,*case["history"],case["target"],case["reference"]])
    body = "".join(" ".join(map(str,line))+"\n" for line in lines).encode()
    return dict(cases=cases,inputs={str(p):r.t.digest(p) for p in paths},body=sha256(body).hexdigest()),body


def run():
    spec,body = prepare()
    path = ROOT/"plan.json"
    if path.exists():
        check(r.read(path)==spec,"inputs changed")
    else:
        path.write_text(json.dumps(spec))
    for config in CONFIGS:
        dest = ROOT/f"{config}.tsv"
        if dest.exists():
            continue
        data = subprocess.check_output([CLI,"margins-down",r.MODEL,*config.split("-"),
                                       "2048",*PATHS.values()],input=body,timeout=300)
        with dest.open("xb") as f:
            f.write(data)
        print(config,len(data),flush=True)


if __name__=="__main__":
    run()
