"""Score free answers from the frozen, operator-only and full arithmetic replay fits."""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.trajectory import exp, read, banks, vocab, protocol, summary, measure
from experiments.vocabulary_eval import BACKENDS

ARMS=("base","wide","full")
TRANSFER=("sensors","votes")


def artifact(source,out,arm,model_id):
    if arm=="base":
        return None,exp.BASE
    if arm not in ARMS:
        raise ValueError("unknown arm")
    root=source if arm=="wide" else out
    stats=read(root,"fit")
    path=root/(arm+".slie")
    blob=path.read_bytes()
    count=88 if arm=="wide" else 2*(32+sum(len(t) for t in read(out,"replay")["traces"].values()))
    if (stats["targets"]!="96" or stats["guarded_targets"]!=str(count)
            or stats["protected_targets"]!=str(count) or stats["parent_id"]!=exp.BASE
            or blob[24:56].hex()!=model_id or blob[-32:].hex()!=stats["adapter_id"]
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("wrong adapter")
    return path,stats["adapter_id"]


def groups():
    return dict(**banks(),diagnostic=vocab.evaluation("confirmation")["control"])


def scores(entries,tasks=None):
    if tasks is None:
        tasks=groups()
    if set(entries)!=set(tasks):
        raise ValueError("missing evaluation group")
    result={}
    for k,batch in tasks.items():
        entry=entries[k]
        s=summary(batch,entry)
        loops=0
        for name,trace in entry["traces"].items():
            if (len(trace)==exp.LIMIT and not entry["rows"][name]["ended"]
                    and len({t[0] for t in trace[-8:]})==1):
                loops+=1
        result[k]=dict(correct=s["correct"],triples=s["triples"],passed=s["passed"],
                       wrong=len(s["wrong"]),unknown=len(s["unknown"]),loops=loops)
    return result


def compare(base,child,transfer=TRANSFER):
    def total(metrics,key):
        return sum(metrics[k][key] for k in transfer)
    lost={k:sorted(set(base[k]["passed"])-set(child[k]["passed"])) for k in base}
    gained={k:sorted(set(child[k]["passed"])-set(base[k]["passed"])) for k in base}
    qualified=(not any(lost.values()) and all(child[k]["correct"]==n for k,n in
               (("train",48),("replay",12),("arithmetic",24))) and
               all(total(child,key)>total(base,key) for key in ("correct","triples")))
    return dict(lost=lost,gained=gained,qualified=qualified)


def run(source,out,model,backend,arm):
    spec=protocol(model)
    if read(out,"protocol")!=spec:
        raise ValueError("changed protocol")
    path,digest=artifact(source,out,arm,spec["model"])
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        slot=engine._stage(path,digest,exp.BASE) if path else 0
        entries={k:measure(engine,slot,batch) for k,batch in groups().items()}
    result=scores(entries)
    exp.save(out/f"{backend}-{arm}.json",dict(backend=backend,adapter=digest,release=False,
                                             entries=entries,metrics=result))
    print(backend,arm,{k:(v["correct"],v["triples"],v["loops"]) for k,v in result.items()},flush=True)


def judge(source,out,model):
    spec=protocol(model)
    if spec!=read(out,"protocol") or read(source,"protocol")!=vocab.protocol(model):
        raise ValueError("changed protocol")
    report={}
    for backend in BACKENDS:
        results={}
        for arm in ARMS:
            _,digest=artifact(source,out,arm,spec["model"])
            record=read(out,f"{backend}-{arm}")
            checks=scores(record["entries"])
            if (checks!=record["metrics"] or record["backend"]!=backend
                    or digest!=record["adapter"] or record["release"] is not False):
                raise ValueError("invalid report")
            if backend=="cpu" and arm=="base" and record["entries"]["replay"]!=read(out,"replay"):
                raise ValueError("frozen replay mismatch")
            results[arm]=checks
        report[backend]={a:compare(results["base"],results[a]) for a in ARMS[1:]}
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
    if args.action in BACKENDS:
        for arm in args.arms or ARMS:
            run(args.source,args.out,args.model,args.action,arm)
    else:
        result=judge(args.source,args.out,args.model)
        if args.action=="judge":
            exp.save(args.out/"results.json",result)
        elif read(args.out,"results")!=result:
            raise ValueError("different outcome")
        print(result["gates"])
