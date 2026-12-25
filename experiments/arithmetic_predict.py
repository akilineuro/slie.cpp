"""Freeze cross-task alerts before seeing full-strength answers."""
import csv
from dataclasses import asdict
import json
import subprocess
import sys
from arithmetic_panel import ROOT, collect, PARENT, LOW, r, check, identity
from stride_warning_predict import panels, CLI, serialize, read_scores
from stride_batch_grade import transfer
from slie_cpp.arithmetic_check import grade
from slie_cpp.margin_warning import predict


def verify(spec,bank):
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{v[0] for row in bank for v in row})
    lines,grades = [],[]
    for row,n,task in zip(bank,spec["lengths"],spec["tasks"],strict=True):
        line = transfer.line(row,pieces,n)
        lines.append(line.hex())
        grades.append(grade(line,*task[:4]))
    return lines,grades


def ids_of(row):
    return [t[0] for t in row]


def freeze(run=False):
    spec,prompts,banks = collect()
    files = [__file__,"python/slie_cpp/arithmetic_check.py",ROOT/"plan.json",
             ROOT/"parent.json",ROOT/"low.json"]
    inputs = {str(p):r.t.digest(p) for p in files}
    marks = {key:verify(spec,bank)[1] for key,bank in banks.items()}
    ids = [i for i,(a,b) in enumerate(zip(marks["parent"],marks["low"],strict=True))
           if a==b=="pass" and ids_of(banks["parent"][i])==ids_of(banks["low"][i])]
    print("eligible",len(ids),flush=True)
    check(ids,"empty cohort")
    margins = {i:[] for i in ids}
    names = {identity(PARENT):"parent",identity(LOW):"low"}
    for index,chunk in enumerate(panels(prompts,banks["parent"],ids)):
        dest = ROOT/f"chunk-{index}.tsv"
        rows = [v for _,v in chunk]
        if run:
            data = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal","int4","2048",PARENT,LOW],
                                           input=b"".join(map(serialize,rows)),timeout=300)
            with dest.open("xb") as f:
                f.write(data)
        inputs[str(dest)] = r.t.digest(dest)
        table = read_scores(dest,names,rows)
        with dest.open() as f:
            check(all(v["rank"]=="1" for v in csv.DictReader(f,delimiter="\t")
                      if v["adapter"] in names),"greedy mismatch")
        for (i,_),a,b in zip(chunk,table["parent"],table["low"],strict=True):
            margins[i].append((a,b))
    check(all(len(margins[i])==len(banks["parent"][i]) for i in ids),"coverage")
    result = dict(inputs=inputs,marks=marks,ids=ids,decisions=sum(map(len,margins.values())),
                  warning=asdict(predict(margins,50)))
    dest = ROOT/"prediction.json"
    if run:
        with dest.open("x") as f:
            json.dump(result,f)
    check(r.read(dest)==json.loads(json.dumps(result)),"prediction mismatch")
    return spec,banks,result


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(freeze(sys.argv[1]=="run")[-1]["warning"])
