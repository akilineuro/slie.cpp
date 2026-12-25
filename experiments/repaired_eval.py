"""Evaluate the trained repair directly, without retrieval or test-assisted selection."""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.repaired_fit import BACKENDS, panels, plan, read, exp
from experiments.trajectory_eval import measure, scores


def check_files(root,out,model):
    return check_protocol(plan(root),out,model)


def check_protocol(spec,out,model):
    if spec!=read(out,"protocol"):
        raise ValueError("changed trial")
    with model.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=spec["model"]:
            raise ValueError("checkpoint mismatch")
    blob=(out/"repair.slie").read_bytes()
    digest=read(out,"fit")["adapter_id"]
    if (hashlib.sha256(blob[:-32]).digest()!=blob[-32:] or blob[-32:].hex()!=digest
            or blob[24:56].hex()!=spec["model"]):
        raise ValueError("changed candidate")
    return digest


def run(out,model,digest,tasks,backend):
    trials={}
    with exp.Engine(model,backend=backend,concurrency=12,kv_bytes=96<<20) as engine:
        slot=engine._stage(out/"repair.slie",digest,exp.BASE)
        for name,head in (("base",0),("trained",slot)):
            entries={group:measure(engine,head,batch) for group,batch in tasks.items()}
            metrics=scores(entries,tasks)
            trials[name]=dict(entries=entries,metrics=metrics)
            print(backend,name,{k:(r["correct"],r["triples"]) for k,r in metrics.items()},flush=True)
    exp.save(out/(backend+".json"),dict(backend=backend,adapter=digest,trials=trials,release=False))


def compare(base,trained):
    changes={}
    for k,b in base.items():
        candidate=trained[k]
        changes[k]=dict(gains=sorted(set(candidate["passed"])-set(b["passed"])),
                        losses=sorted(set(b["passed"])-set(candidate["passed"])),
                        triples=candidate["triples"]-b["triples"])
    passed=(trained["source"]["correct"]==12 and not any(c["losses"] for c in changes.values())
            and all(changes[k]["gains"] and changes[k]["triples"]>0
                    for k in ("renamed","operands","phrasing")))
    return dict(changes=changes,passed=passed)


def judge(out,digest,tasks):
    reports={}
    for b in BACKENDS:
        r=read(out,b)
        if (r["backend"]!=b or r["adapter"]!=digest or r["release"] is not False
                or set(r["trials"])!={"base","trained"}):
            raise ValueError("invalid trial identity")
        metrics={}
        for name,arm in r["trials"].items():
            metrics[name]=scores(arm["entries"],tasks)
            if metrics[name]!=arm["metrics"]:
                raise ValueError("changed answers")
        reports[b]=compare(**metrics)
    return dict(reports=reports,passed=all(r["passed"] for r in reports.values()),release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=(*BACKENDS,"judge","audit"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    a=parser.parse_args()
    digest=check_files(a.root,a.out,a.model)
    tasks=panels(a.root)
    if a.action in BACKENDS:
        run(a.out,a.model,digest,tasks,a.action)
    else:
        result=judge(a.out,digest,tasks)
        if a.action=="judge":
            exp.save(a.out/"results.json",result)
        elif result!=read(a.out,"results"):
            raise ValueError("changed judgment")
        print(result)
