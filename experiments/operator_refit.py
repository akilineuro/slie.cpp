"""Diagnose failed operator decisions and test a fixed-rank update offline."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import operand_order as order, live_scores, token_traces

fit,prev=order.fit,order.prev
IDS=(481,6306,760)
LARCH="combine_larch__original_0"
CASES={LARCH:([9710,9999],6306,760),
       **{f"amount_{fruit}__both_2":([7015,20034],481,6306) for fruit in ("banana","cherry")}}


def groups():
    return {"past_history_prior_new_original":prev.old.fresh()["original"],
            "both":order.panels()["both"]}


def observe(a,backend,path,digest,parent,reference=None,solo=False):
    records={}
    with fit.exp.Engine(a.model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        slot=engine._stage(path,digest,parent) if path else 0
        for group,tasks in groups().items():
            batches=[[t] for t in tasks if t.name in CASES] if solo else [tasks]
            for batch in batches:
                observer=live_scores.Observed(engine,IDS)
                entry=order.crossed.measure(observer,slot,batch)
                if reference is not None and reference[group]!=entry:
                    raise ValueError("changed trace under observation")
                for t,rows in zip(batch,observer.rows.values(),strict=True):
                    if t.name not in CASES:
                        continue
                    prefix,target,other=CASES[t.name]
                    value=live_scores.decision(dict(prefix=prefix,target=target,other=other),rows,IDS)
                    records[t.name]=dict(**value,line=entry["rows"][t.name]["line"],
                                          ok=entry["rows"][t.name]["ok"])
    if records.keys()!=CASES.keys():
        raise ValueError("incomplete operator measurements")
    return records


def diagnose(a):
    source=a.source/"head"
    spec=fit.read(source,"protocol")
    digest=prev.check(spec,source,a.model)
    heads={"base":(None,None,None),"varied":(a.varied/"repair.slie",spec["varied"],fit.exp.BASE),
           "order":(source/"repair.slie",digest,spec["varied"])}
    report={}
    for b in fit.BACKENDS:
        report[b]={}
        ref=fit.read(a.source,b)["entries"]
        token_traces.audit(a.build/"slie",a.model,ref,fit.exp.LIMIT)
        for arm,params in heads.items():
            report[b][arm]={}
            for mode in ("batch","solo"):
                observed=observe(a,b,*params,reference=ref["order"] if mode=="batch" and arm=="order" else None,
                                 solo=mode=="solo")
                report[b][arm][mode]=observed
                print(b,arm,mode,[(k,round(v["margin"],4)) for k,v in observed.items()],flush=True)
    fit.exp.save(a.dest/"diagnosis.json",dict(devices=report,order=digest,release=False))


def confirm(a):
    from experiments.refit_trial import lineage
    parent,digest=lineage(a.source/"head"/"repair.slie",a.dest/"repair.slie")
    previous=fit.read(a.dest,"diagnosis")
    if previous["order"]!=parent:
        raise ValueError("unexpected parent")
    report={}
    for b in fit.BACKENDS:
        report[b]={}
        for mode in ("batch","solo"):
            observed=observe(a,b,a.dest/"repair.slie",digest,parent,solo=mode=="solo")
            for k,r in observed.items():
                before=previous["devices"][b]["order"][mode][k]
                if before["ok"] or before["margin"]>=0:
                    raise ValueError("missing recorded failure")
                r["competitor_drift"]=r["other"]-before["other"]
                r["target_change"]=r["target"]-before["target"]
                if (r["token"]==CASES[k][1])!=r["ok"]:
                    raise ValueError("operator and full answer disagree")
            report[b][mode]=observed
            print(b,mode,[(k,round(v["margin"],5)) for k,v in observed.items()],flush=True)
    fit.exp.save(a.dest/"observed.json",dict(parent=parent,child=digest,devices=report,release=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("action",choices=("diagnose","confirm"))
    p.add_argument("--source",type=Path,default=Path("runs/order-replay"))
    p.add_argument("--varied",type=Path,default=Path("runs/names/varied"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    a=p.parse_args()
    if a.action=="diagnose":
        a.dest.mkdir(mode=0o700)
        diagnose(a)
    else:
        confirm(a)


if __name__=="__main__":
    main()
