"""Diagnostic follow-up reusing the frozen and operator-only control runs."""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import trajectory_eval as trial
from experiments.trajectory import protocol,read,measure,exp


def artifact(reference,out,model):
    spec=protocol(model,True)
    if (read(out,"protocol")!=spec or read(reference,"protocol")!=protocol(model)
            or read(out,"replay")!=read(reference,"replay")):
        raise ValueError("changed replay protocol")
    rows=(out/"fit.ids").read_text().splitlines()
    if len(rows)!=156 or rows[:60]!=(reference/"fit.ids").read_text().splitlines()[:60]:
        raise ValueError("different training data")
    positions=sum(len(row.split())-1-int(row.split()[0]) for row in rows[48:])
    stats=read(out,"fit")
    path=out/"full.slie"
    blob=path.read_bytes()
    if (stats["targets"]!="96" or stats["guarded_targets"]!=str(positions*2)
            or stats["protected_targets"]!=str(positions*2) or stats["parent_id"]!=exp.BASE
            or blob[24:56].hex()!=spec["model"] or blob[-32:].hex()!=stats["adapter_id"]
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("wrong adapter")
    return path,stats["adapter_id"]


def run(reference,out,model,backend):
    path,digest=artifact(reference,out,model)
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        slot=engine._stage(path,digest,exp.BASE)
        entries={k:measure(engine,slot,batch) for k,batch in trial.groups().items()}
    result=trial.scores(entries)
    exp.save(out/f"{backend}-operands.json",dict(backend=backend,adapter=digest,release=False,
                                                 entries=entries,metrics=result))
    print(backend,{k:(v["correct"],v["triples"],v["loops"]) for k,v in result.items()})


def training_paths(records,entry):
    """Partition outcomes by whether generation reached the trained operator context."""
    counts={}
    for i,t in enumerate(trial.groups()["train"]):
        repair=records[i]
        left=records[60+2*i]
        if left[1:]!=repair[1:-1] or not 0<left[0]<len(left)-1 or repair[0]!=len(left)-1:
            raise ValueError("invalid training context")
        prefix=left[1+left[0]:]
        trace=[token for token,_,_ in entry["traces"][t.name]]
        if trace[:len(prefix)]!=prefix:
            key="different_opening"
        elif trace[len(prefix):len(prefix)+1]!=repair[-1:]:
            key="different_operator"
        else:
            key="matched_operator"
        item=counts.setdefault(key,dict(total=0,correct=0,loops=0))
        item["total"]+=1
        row=entry["rows"][t.name]
        item["correct"]+=int(row["ok"])
        item["loops"]+=int(len(trace)==exp.LIMIT and not row["ended"] and len(set(trace[-8:]))==1)
    return counts


def analyze(source,reference,out,model):
    _,digest=artifact(reference,out,model)
    if trial.judge(source,reference,model)!=read(reference,"results"):
        raise ValueError("reference changed")
    changes={}
    paths={}
    records=[list(map(int,line.split())) for line in (out/"fit.ids").read_text().splitlines()]
    for backend in trial.BACKENDS:
        record=read(out,f"{backend}-operands")
        metrics=trial.scores(record["entries"])
        if (record["metrics"]!=metrics or record["adapter"]!=digest or
                record["backend"]!=backend or record["release"] is not False):
            raise ValueError("report changed")
        paths[backend]={arm:training_paths(records,read(reference,f"{backend}-{arm}")["entries"]["train"])
                        for arm in trial.ARMS}
        paths[backend]["operands"]=training_paths(records,record["entries"]["train"])
        changes[backend]={arm:trial.compare(read(reference,f"{backend}-{arm}")["metrics"],metrics)
                          for arm in ("base","full")}
    return dict(changes=changes,training_paths=paths,development_only=True,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","reference","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("action",choices=(*trial.BACKENDS,"analyze","audit"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    args=parser.parse_args()
    if args.action in trial.BACKENDS:
        run(args.reference,args.out,args.model,args.action)
    else:
        result=analyze(args.source,args.reference,args.out,args.model)
        if args.action=="analyze":
            exp.save(args.out/"results.json",result)
        elif read(args.out,"results")!=result:
            raise ValueError("changed diagnostic")
        print({k:v["base"]["qualified"] for k,v in result["changes"].items()})
