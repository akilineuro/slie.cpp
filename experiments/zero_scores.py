"""Check trainer NLL on all selected decisions against the native Metal inference path."""
from collections import defaultdict
import csv
from io import StringIO
import json
import math
import subprocess
import sys

from zero_fit import OUT,PARENT,ARMS,build,validate,r,check

CLI = "build-targets/slie"


def choices(body):
    for row in body.decode().splitlines():
        if not row.startswith("span-at "):
            continue
        prompt,first,*ids = map(int,row.split()[1:])
        for j in range(first,len(ids)):
            ref = 0 if ids[j] else 1
            yield [prompt,*ids[:j+1],ref]


def audit():
    plan,bodies = build()
    check(plan==r.read(OUT/"plan.json"),"plan")
    inputs = {k:list(choices(body)) for k,body in bodies.items()}
    check(inputs["first"]==[row for j,row in enumerate(inputs["span"]) if j%7 in (0,6)],"matched decisions")
    paths = [PARENT,*(OUT/f"{arm}.slie" for arm in ARMS)]
    names = {p.read_bytes()[-32:].hex():k for p,k in zip(paths,("parent",*ARMS),strict=True)}
    for arm in ARMS:
        validate(plan,arm)
    payload = "".join(" ".join(map(str,row))+"\n" for row in inputs["span"]).encode()
    raw = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal","int4","2048",*paths],
                                  input=payload,timeout=180)
    table = defaultdict(dict)
    for rec in csv.DictReader(StringIO(raw.decode()),delimiter="\t"):
        if rec["adapter"]=="base":
            continue
        arm = names[rec["adapter"]]
        i = int(rec["row"])
        row = inputs["span"][i]
        check(i not in table[arm] and int(rec["target"])==row[-2] and
              int(rec["position"])==len(row)-3 and math.isfinite(float(rec["nll"])),"score")
        table[arm][i] = rec
    for arm in names.values():
        check(set(table[arm])==set(range(56)),"coverage")
    for arm in ARMS:
        rows = [i for i,row in enumerate(inputs["span"]) if row in inputs[arm]]
        info = r.read(OUT/f"{arm}.json")["info"]
        check(len(rows)==int(info["targets"]),"count")
        for key,field in (("parent","initial_nll"),(arm,"training_nll")):
            nll = sum(float(table[key][j]["nll"]) for j in rows)/len(rows)
            print(arm,key,nll,"error",abs(nll-float(info[field])),flush=True)
            check(abs(nll-float(info[field]))<.001,"Metal NLL mismatch")
    for key in names.values():
        print(key,[sum(int(table[key][j]["rank"])==1 for j in group)
                   for group in (range(0,56,7),range(6,56,7))])
    (OUT/"scores.tsv").write_bytes(raw)


if __name__=="__main__":
    audit()
