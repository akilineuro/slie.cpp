"""Build one-position repairs and replay protection from previous local trials."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import operator_refit as op, operand_ablation as ablation


def training(a):
    root=a.source/"head"
    parent=op.prev.check(op.fit.read(root,"protocol"),root,a.model)
    previous=op.fit.read(a.dest,"diagnosis")
    if previous["order"]!=parent or previous["release"] is not False:
        raise ValueError("unmatched diagnosis")
    repairs=[]
    for tasks in op.groups().values():
        for task in tasks:
            if task.name not in op.CASES:
                continue
            prefix,want,other=op.CASES[task.name]
            for b in op.fit.BACKENDS:
                for mode in ("batch","solo"):
                    row=previous["devices"][b]["order"][mode][task.name]
                    if row["ok"] or row["token"]!=other or not row["margin"]<0:
                        raise ValueError("missing operator failure")
            repairs.append(task)
    guards=[]
    cases=ablation.cases()
    saved={}
    for b in op.fit.BACKENDS:
        data=op.fit.read(a.ablation,b)
        if (data["backend"]!=b or data["protocol"]["on"]!=parent
                or data["protocol"]["tests"]!={k:[vars(t) for t in tasks] for k,tasks in cases.items()}):
            raise ValueError("unexpected reversal controls")
        op.token_traces.audit(a.build/"slie",a.model,data["entries"],op.fit.exp.LIMIT)
        if ablation.verify(data,data["protocol"],cases)!=op.fit.read(a.ablation,"results")[b]:
            raise ValueError("changed reversal evidence")
        saved[b]=data["entries"]["on"]
    for k,tasks in cases.items():
        if k.startswith("absent"):
            continue
        entries=[saved[b][k] for b in op.fit.BACKENDS]
        guards.extend(t for t in tasks if t.target in ("-","^") and
                      all(e["rows"][t.name]["ok"] for e in entries))
    texts=[]
    for t in repairs+guards:
        left=t.prompt+" "+t.left
        texts.extend((left,left+" "+t.target))
    ids=op.prev.batch_encode(a.build,a.model,texts)
    rows=[]
    for i,t in enumerate(repairs+guards):
        prompt,answer=texts[2*i:2*i+2]
        if ids[answer]!=ids[prompt]+[{"-":481,"^":6306}[t.target]]:
            raise ValueError("unexpected operator boundary")
        if i<len(repairs) and ids[prompt][-2:]!=op.CASES[t.name][0]:
            raise ValueError("decision prefix mismatch")
        rows.append([len(ids[prompt]),*ids[answer]])
    old=[list(map(int,line.split())) for line in (root/"fit.ids").read_text().splitlines()]
    if len(repairs)!=3 or len(guards)!=14 or len(old)!=65:
        raise ValueError("changed repair or guard split")
    return rows+old


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--source",type=Path,default=Path("runs/order-replay"))
    parser.add_argument("--ablation",type=Path,default=Path("runs/operand-ablation"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    print(op.fit.exp.lines(training(parser.parse_args())),end="")
