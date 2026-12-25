"""Freeze warnings from partial update margins before full-strength generation."""
from dataclasses import asdict
from hashlib import sha256
import csv
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

from stride_warning_panel import ROOT, PARENT, LOW, collect, r, check
from stride_margin import CLI as OLD, identity, read_scores, serialize
from slie_cpp.margin_warning import predict

CLI = Path("build-warning/slie")


def panels(prompts,bank,ids):
    chunk,size = [],0
    for i in ids:
        p = prompts[i]
        tokens = [t[0] for t in bank[i]]
        group = [(i,[len(p),*p,*tokens[:j+1],int(t==0)]) for j,t in enumerate(tokens)]
        n = sum(len(serialize(row)) for _,row in group)
        check(0<n<=1<<20,"single line scoring limit")
        if size+n>1<<20:
            yield chunk
            chunk,size = [],0
        chunk.extend(group)
        size += n
    if chunk:
        yield chunk


def run_score(cli,payload):
    start = monotonic()
    data = subprocess.check_output([cli,"margins-down",r.MODEL,"metal","int4","2048",PARENT,LOW],
                                   input=payload,timeout=300)
    return data,monotonic()-start


def freeze(run):
    spec,prompts,banks,ids = collect(False)
    files = [__file__,CLI,OLD,"python/slie_cpp/margin_warning.py",ROOT/"plan.json",
             ROOT/"cohort.json",ROOT/"parent.json",ROOT/"low.json"]
    manifest = {str(p):r.t.digest(p) for p in files}
    names = {identity(PARENT):"parent",identity(LOW):"low"}
    result = {i:[] for i in ids}
    counts = []
    for index,chunk in enumerate(panels(prompts,banks["parent"],ids)):
        rows = [v for _,v in chunk]
        payload = b"".join(map(serialize,rows))
        dest = ROOT/f"chunk-{index}.tsv"
        if run:
            check(not dest.exists(),"existing scores")
            data,seconds = run_score(CLI,payload)
            with dest.open("xb") as f:
                f.write(data)
            print(index,len(rows),seconds,flush=True)
        table = read_scores(dest,names,rows)
        with dest.open() as f:
            check(all(v["rank"]=="1" for v in csv.DictReader(f,delimiter="\t")
                      if v["adapter"] in names),"greedy decision disagreement")
        for (i,_),a,b in zip(chunk,table["parent"],table["low"],strict=True):
            result[i].append((a,b))
        counts.append([len(chunk),sha256(payload).hexdigest(),r.t.digest(dest)])
    check(all(len(result[i])==len(banks["parent"][i]) for i in ids),"coverage")
    report = dict(manifest=manifest,counts=counts,warning=asdict(predict(result,50)))
    dest = ROOT/"prediction.json"
    if run:
        with dest.open("x") as f:
            json.dump(report,f)
    check(r.read(dest)==json.loads(json.dumps(report)),"warning mismatch")
    return spec,banks,ids,report["warning"]


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(freeze(sys.argv[1]=="run")[-1])
