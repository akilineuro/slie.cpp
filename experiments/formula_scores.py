"""Post-trial teacher-forced comparison on exact reference expressions."""
import ast
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.analyze_formula_transfer import locked,q,exact
from experiments.formula_transfer import BANKS
from experiments.formula_fit import encode
from experiments.down_scores import split


def references(groups,training):
    for t in groups["repairs"]:
        yield "repairs",q.prompt(t),training[q.prompt(t)]
    for name,rows in BANKS.items():
        for (expr,*_),t in zip(rows,groups[name],strict=True):
            coeff,_,a,b,_ = t
            text = "".join({"x":a,"y":b}.get(k,k) for k in expr)
            answer = " "+ast.unparse(ast.parse(text,mode="eval"))+"\n"
            if not exact(a,b,coeff,answer.encode()):
                raise ValueError("reference changed during rendering")
            yield name,q.prompt(t),answer


def run(build,model,source,out):
    groups,plan = locked(build,model,source,out)
    report = json.loads((out/"fit.json").read_text())
    data = list(references(groups,report["training"]))
    cli = build/"slie"
    ids = encode(cli,model,[s for _,p,t in data for s in (p,p+t)])
    starts,sequences,lines = [],[],[]
    for _,p,t in data:
        start,seq = len(ids[p]),ids[p+t]
        if seq[:start]!=ids[p]:
            raise ValueError("misaligned prefix")
        lines.append(" ".join(map(str,(start,*seq)))+"\n")
        starts.append(start)
        sequences.append(seq)
    names = ["base",plan["digest"]]
    results = {}
    for backend in ("metal","cpu"):
        cmd = [cli,"compare-down",model]+(["--metal"] if backend=="metal" else [])+[out/"candidate.slie"]
        text = subprocess.check_output(cmd,input="".join(lines),text=True,timeout=300)
        results[backend] = split(text,names,starts,sequences)
    summary = {}
    for name in ("repairs",*BANKS):
        rows = [i for i,row in enumerate(data) if row[0]==name]
        pairs = []
        for i in rows:
            for k in names:
                pairs.extend(zip(results["cpu"][k][i],results["metal"][k][i],strict=True))
        drift = max(abs(a[1]-b[1]) for a,b in pairs)
        different = sum(a[0]!=b[0] for a,b in pairs)
        def mean_loss(k):
            losses = [v for i in rows for _,v in results["cpu"][k][i]]
            return math.fsum(losses)/len(losses)
        old,new = map(mean_loss,names)
        summary[name] = dict(tokens=len(pairs)//2,before=old,after=new,delta=new-old,
                             max_cpu_metal_error=drift,winner_mismatches=different)
    for key,label in (("before","initial_nll"),("after","training_nll")):
        measured = summary["repairs"][key]
        if report.get("body_only"):
            rows = results["cpu"][names[int(key=="after")]]
            losses = [v for (name,_,_),row in zip(data,rows,strict=True)
                      if name=="repairs" for _,v in row[:-1]]
            measured = math.fsum(losses)/len(losses)
        if abs(measured-float(report["info"][label]))>.005:
            raise ValueError("training score disagrees")
    (out/"details.json").write_text(json.dumps(results,allow_nan=False))
    return summary


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
