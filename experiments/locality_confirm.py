"""Independent function renames and interleaved negative controls after scope selection."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.locality_eval import (protocol,router,route,selection,measure,scores,Routed,
                                       read,exp,vocab,tasks,BACKENDS,ARMS)
from experiments.locality import Unseen

NAMES=("fold_bits reduce_flags parse_pair simplify merge_tags transform compose get_output "
       "evaluate_pair join_rows resolve_options make_result process compare_fields recode map_values").split()
RULE=("Require all selected contracts to gain correct answers and complete triples, no losses, "
      "and identical fallback traces on both backends. Only the function name may differ. Offline only.")


def prepare(out,spec):
    selected=selection(out,spec)["indices"]
    if len(selected)!=3:
        raise ValueError("this replication requires one selected triple")
    original=vocab.training()
    batch=[]
    for i,name in enumerate(NAMES):
        for j in selected:
            t=original[j]
            batch.append(vocab.Task(name+"__"+t.name.split("__")[1],t.left,t.right,t.target))
        for j,op in enumerate(vocab.prior.ARITH):
            batch.append(Unseen(f"{name}__arithmetic_{j}",t.left,t.right,op))
    prior={t.prompt.splitlines()[0] for bank in [original,*tasks().values()] for t in bank}
    if (len({t.prompt for t in batch})!=96 or
            len({t.prompt.splitlines()[0] for t in batch}-prior)!=16):
        raise ValueError("overlapping replication")
    table=router(out,spec)
    if any(route(table,spec,t.prompt)!=(i%6<3) for i,t in enumerate(batch)):
        raise ValueError("control inside scope")
    plan=dict(policy=RULE,release=False,selection=read(out,"selection"),
              prompts=[dict(name=t.name,prompt=t.prompt,target=t.target) for t in batch])
    return table,batch,plan


def metrics(entries,batch):
    if set(entries)!= {"rows","traces"} or any(set(v)!={t.name for t in batch} for v in entries.values()):
        raise ValueError("incomplete batch")
    groups={k:[t for i,t in enumerate(batch) if (i%6<3)==inside]
            for k,inside in (("supported",True),("control",False))}
    split={k:{field:{t.name:rows[t.name] for t in bank} for field,rows in entries.items()}
           for k,bank in groups.items()}
    return scores(split,groups)


def run(source,out,model,backend,spec,table,batch):
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        slot=engine._stage(source/"answer.slie",spec["adapter"],exp.BASE)
        for arm in ARMS:
            worker=Routed(engine,table,spec) if arm=="local" else engine
            entries=measure(worker,0 if arm=="base" else slot,batch)
            data=metrics(entries,batch)
            exp.save(out/f"confirm-{backend}-{arm}.json",dict(backend=backend,arm=arm,
                     adapter=exp.BASE if arm=="base" else spec["adapter"],entries=entries,metrics=data,release=False))
            print(backend,arm,{k:(v["correct"],v["triples"],v["loops"]) for k,v in data.items()},flush=True)


def analyze(out,spec,table,batch):
    report={}
    for backend in BACKENDS:
        data={a:read(out,f"confirm-{backend}-{a}") for a in ARMS}
        for arm,d in data.items():
            if (d["backend"]!=backend or d["arm"]!=arm or d["release"] is not False or
                    d["adapter"]!=(exp.BASE if arm=="base" else spec["adapter"]) or
                    d["metrics"]!=metrics(d["entries"],batch)):
                raise ValueError("invalid result")
        for t in batch:
            expected="global" if route(table,spec,t.prompt) else "base"
            for field in ("rows","traces"):
                if data[expected]["entries"][field][t.name]!=data["local"]["entries"][field][t.name]:
                    raise ValueError("mixed inference mismatch")
        report[backend]={}
        for arm in ARMS[1:]:
            result={}
            for k,base in data["base"]["metrics"].items():
                new=data[arm]["metrics"][k]
                result[k]=dict(gains=sorted(set(new["passed"])-set(base["passed"])),
                               losses=sorted(set(base["passed"])-set(new["passed"])),
                               triple_gain=new["triples"]-base["triples"])
            report[backend][arm]=result
    passed=all(not any(k["losses"] for k in r["local"].values()) and r["local"]["supported"]["gains"]
               and r["local"]["supported"]["triple_gain"]>0 for r in report.values())
    return dict(report=report,local_passed=passed,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("freeze","judge","audit",*BACKENDS))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    a=parser.parse_args()
    spec=protocol(a.source,a.model)
    if read(a.out,"protocol")!=spec:
        raise ValueError("different model or scope")
    table,batch,plan=prepare(a.out,spec)
    if a.action=="freeze":
        exp.save(a.out/"confirmation.json",plan)
    elif read(a.out,"confirmation")!=plan:
        raise ValueError("changed replication")
    elif a.action in BACKENDS:
        run(a.source,a.out,a.model,a.action,spec,table,batch)
    else:
        report=analyze(a.out,spec,table,batch)
        if a.action=="judge":
            exp.save(a.out/"confirmation-results.json",report)
        elif read(a.out,"confirmation-results")!=report:
            raise ValueError("replication changed")
        print(report["local_passed"])
