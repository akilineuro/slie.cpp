"""Evaluate equal-size single-template and diverse probes against reserved contracts."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import contract_readout as ridge
from experiments.wording import TEST,OPS,ARITH,exp,read,groups

CLASSES = (*OPS,*ARITH)
ARMS = ("single","diverse")


def validate(data):
    banks = groups()
    tasks = [(key,t) for key,bank in banks.items() for t in bank]
    if (data["release"] is not False or set(data["watched"])!=set(CLASSES)
            or len(set(data["watched"].values()))!=6 or len({t.prompt for k,t in tasks})!=192):
        raise ValueError("incorrect trial setup")
    for (key,t),r in zip(tasks,data["rows"],strict=True):
        if ((key,t.name,t.prompt,t.target)!=(r["bank"],r["name"],r["prompt"],r["target"])
                or r["ids"][-1]!=data["watched"][t.target] or not 0<r["prompt_tokens"]<r["first"]==len(r["ids"])-1):
            raise ValueError("incorrect fixture or label")
    return {key:[i for i,r in enumerate(data["rows"]) if r["bank"]==key] for key in banks}


def analyze(out):
    data = read(out,"protocol")
    sets = validate(data)
    rows = data["rows"]
    scores,features,_ = ridge.load(out,data)
    kernel = ridge.gram(features)
    labels = [r["target"] for r in rows]
    test = sum((sets[k] for k in (*TEST,"control")),[])
    for arm in ARMS:
        scores[arm] = ridge.predict(kernel,labels,sets[arm]+sets["replay"],test,classes=CLASSES)
    report = {key:{name:ridge.metrics(rows,values,sets[key]) for name,values in scores.items()}
              for key in (*TEST,"control")}
    return dict(scores=report,release=False,model=data["model"],ridge=ridge.RIDGE)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    result=analyze(args.out)
    if args.audit:
        if result!=read(args.out,"readout"):
            raise ValueError("probe mismatch")
    else:
        exp.save(args.out/"readout.json",result)
    for key,values in result["scores"].items():
        print(key,values)
