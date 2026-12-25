"""Audit visible stream pauses and prompt deadlines for paired Metal passes."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.arrival_load import gaps, long_prompt, on_time
from experiments.audit_overload import audit, check, phase_result
from experiments.audit_pending import check_budget, check_classes, paired
from experiments.http_load import quantiles
from experiments.mixed_prefill import specification
from experiments.overload import PHASES


def pause(row):
    # This fixed fixture emits one nonempty text event for every generated
    # token. Reject dropped events instead of counting them as fast output.
    check(len(row["visible"])==row["count"]>=2,"incomplete visible events")
    return max(gaps(row))


def summary(rows,spec,seconds):
    result=phase_result(rows,spec,seconds)
    delivered=[r for r in rows if r["status"]==200]
    pauses=[pause(r) for r in delivered]
    result.update(two_deadlines=sum(on_time(r,dict(spec,gap_ms=None)) for r in delivered),
                  stalled=sum(t*1000>spec["gap_ms"] for t in pauses),
                  max_gap_p95_ms=quantiles(pauses)["p95"] if pauses else None,
                  generated=sum(r["count"] for r in delivered),
                  uncached=sum(r["prompt_tokens"]-r["cached"] for r in delivered))
    return result


def report(control,limited,spec,seconds,labels=("default","64")):
    for name,extended in (("all",None),("short",False),("extended",True)):
        a,b=([r for r in rows if extended is None or long_prompt(r["id"])==extended]
             for rows in (control,limited))
        print(name,labels[0],summary(a,spec,seconds))
        print(name,labels[1],summary(b,spec,seconds))
        both=[(x,y) for x,y in zip(a,b,strict=True) if x["status"]==y["status"]==200]
        paired_gaps=[quantiles([pause(pair[i]) for pair in both])["p95"] for i in (0,1)] if both else []
        print(name,"matched",paired(a,b,spec),"max gap p95 ms",paired_gaps)


def compare(model,library,folders,adaptive=False):
    control,candidate=(64,"adaptive") if adaptive else (0,64)
    check(len(folders) in (2,4),f"supply {candidate},{control} and optionally {control},{candidate}")
    check(len({p.resolve() for p in folders})==len(folders),"duplicate run")
    reference=None
    pooled={candidate:[],control:[]}
    seconds=next(d for phase,d,_ in PHASES if phase=="pressure")
    specs={p:json.loads(json.dumps(specification(model,library,p))) for p in pooled}
    for folder,positions in zip(folders,(candidate,control,control,candidate)):
        spec=specs[positions]
        bank,rows=audit(folder,spec)
        check_classes(bank,256)
        check(reference is None or reference==bank,"different serial banks")
        reference=bank
        samples=[json.loads(line) for line in (folder/"samples.jsonl").read_text().splitlines()]
        before,after=(json.loads((folder/(k+".json")).read_text()) for k in ("before","after"))
        check_budget(samples,before,after,spec["pending_limit"])
        for r in rows:
            if r["status"]==200:
                pause(r)
        pressure=[r for r in rows if r["phase"]=="pressure"]
        pooled[positions].extend(pressure)
        print("pass",positions,summary(pressure,spec,seconds))
        print("extended pass",positions,summary([r for r in pressure if long_prompt(r["id"])],spec,seconds))
    report(pooled[control],pooled[candidate],specs[control],seconds*len(folders)//2,
           ("64","adaptive") if adaptive else ("default","64"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--adaptive",action="store_true",help="compare adaptive to fixed 64")
    parser.add_argument("model",type=Path)
    parser.add_argument("library",type=Path)
    parser.add_argument("folders",nargs="+",type=Path)
    args=parser.parse_args()
    compare(args.model,args.library,args.folders,args.adaptive)
