"""Free, unconstrained answers scored independently of the fitted target path."""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.continuation import TEMPLATES,groups,protocol,exp,read
from experiments.trajectory_eval import scores,compare,measure,BACKENDS

ARMS=("base","operator","answer")


def artifact(source,out,arm,spec):
    if arm=="base":
        return None,exp.BASE
    if arm not in ARMS:
        raise ValueError("unknown arm")
    operator=arm=="operator"
    root=source if operator else out
    stats=read(root,"fit")
    path=root/("full.slie" if operator else "answer.slie")
    blob=path.read_bytes()
    trained,protected=("96","576") if operator else ("576","96")
    if (stats["targets"]!=trained or stats["guarded_targets"]!=protected
            or stats["protected_targets"]!=protected or stats["parent_id"]!=exp.BASE
            or blob[24:56].hex()!=spec["model"] or blob[-32:].hex()!=stats["adapter_id"]
            or (operator and stats["adapter_id"]!=spec["operator_adapter"])
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("adapter mismatch")
    return path,stats["adapter_id"]


def run(source,out,model,backend,arm,spec):
    path,digest=artifact(source,out,arm,spec)
    tasks=groups()
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        slot=engine._stage(path,digest,exp.BASE) if path else 0
        entries={k:measure(engine,slot,batch) for k,batch in tasks.items()}
    metrics=scores(entries,tasks)
    exp.save(out/f"{backend}-{arm}.json",dict(backend=backend,adapter=digest,release=False,
                                             entries=entries,metrics=metrics))
    print(backend,arm,{k:(v["correct"],v["triples"],v["loops"]) for k,v in metrics.items()},flush=True)


def judge(source,out,spec):
    tasks=groups()
    report={}
    for backend in BACKENDS:
        results={}
        for arm in ARMS:
            _,digest=artifact(source,out,arm,spec)
            record=read(out,f"{backend}-{arm}")
            checks=scores(record["entries"],tasks)
            if (checks!=record["metrics"] or record["backend"]!=backend
                    or digest!=record["adapter"] or record["release"] is not False):
                raise ValueError("invalid report")
            if arm=="operator":
                old=read(source,f"{backend}-operands")
                if any(old["entries"][k]!=record["entries"][k] for k in ("train","replay")):
                    raise ValueError("operator control not reproduced")
            results[arm]=checks
        report[backend]={a:compare(results["base"],results[a],TEMPLATES) for a in ARMS[1:]}
    return dict(report=report,gates={a:all(r[a]["qualified"] for r in report.values())
                                    for a in ARMS[1:]},release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=(*BACKENDS,"judge","audit"))
    parser.add_argument("arms",nargs="*")
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    args=parser.parse_args()
    spec=protocol(args.source,args.model)
    if spec!=read(args.out,"protocol"):
        raise ValueError("different protocol")
    if args.action in BACKENDS:
        for arm in args.arms or ARMS:
            run(args.source,args.out,args.model,args.action,arm,spec)
    else:
        result=judge(args.source,args.out,spec)
        if args.action=="judge":
            exp.save(args.out/"results.json",result)
        elif read(args.out,"results")!=result:
            raise ValueError("different outcome")
        print(result["gates"])
