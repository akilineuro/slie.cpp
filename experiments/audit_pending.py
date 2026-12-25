"""Check prompt budget enforcement and delivery by input length."""
import argparse
import json
from itertools import groupby
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_overload import audit, check, phase_result
from experiments.arrival_load import long_prompt, on_time
from experiments.overload import PHASES
from experiments.pending_trial import specification


def check_budget(samples,before,after,budget,minimum=0):
    peak=max(s["pending_prefill"] for s in samples)
    check(all(type(s["pending_prefill"]) is int and s["pending_prefill"]>=0 for s in samples),
          "invalid pending work")
    check(not budget or peak<=budget,"sample exceeds pending limit")
    check(after["rejected_other"]==before["rejected_other"],"unexpected refusal source")
    queue=after["rejected_queue"]-before["rejected_queue"]
    check(queue>0 if minimum else queue==0,"unexpected native queue refusal count")
    pending=after["rejected_pending"]-before["rejected_pending"]
    check(budget or pending==0,"unexpected pending refusal in control")
    return peak,pending


def longest_refusal_run(group):
    # Each group is in scheduled arrival order, independent of finish order.
    return max((sum(1 for _ in span) for refused,span in
                groupby(group,key=lambda r:r["status"]==429) if refused),default=0)


def breakdown(rows,spec,seconds):
    results={}
    for name,extended in (("all",None),("short",False),("extended",True)):
        group=[r for r in rows if extended is None or long_prompt(r["id"])==extended]
        result=phase_result(group,spec,seconds)
        admitted=[r for r in group if r["status"]==200]
        result.update(uncached=sum(r["prompt_tokens"]-r["cached"] for r in admitted),
                      generated=sum(r["count"] for r in admitted),
                      timely_tokens=sum(r["count"] for r in admitted if on_time(r,spec)))
        results[name]=result
    return results


def paired(control,capped,spec):
    """Compare the same offers delivered by both settings, without imputing 429 times."""
    common=[]
    for a,b in zip(control,capped,strict=True):
        check((a["index"],a["id"])==(b["index"],b["id"]),"unpaired offers")
        if a["status"]==b["status"]==200:
            common.append((a,b))
    gained=sum(not on_time(a,spec) and on_time(b,spec) for a,b in common)
    lost=sum(on_time(a,spec) and not on_time(b,spec) for a,b in common)
    return dict(common=len(common),gained=gained,lost=lost)


def check_classes(bank,minimum):
    for i,(_,prompt,cached,_) in enumerate(bank):
        check((prompt-cached>=minimum)==long_prompt(i),"reservation and cohort disagree")


def compare(model,library,folders,reservation=False):
    treatment=256 if reservation else 512
    check(len(folders) in (2,4),f"supply {treatment},0 and optionally 0,{treatment}")
    check(len(set(p.resolve() for p in folders))==len(folders),"duplicate run")
    reference=None
    pooled={treatment:[],0:[]}
    pressure_seconds=next(d for phase,d,_ in PHASES if phase=="pressure")
    specs={}
    for setting in pooled:
        budget,minimum=(512,setting) if reservation else (setting,0)
        specs[setting]=json.loads(json.dumps(specification(model,library,budget,minimum)))
    for folder,setting in zip(folders,(treatment,0,0,treatment)):
        spec=specs[setting]
        bank,rows=audit(folder,spec)
        if reservation:
            check_classes(bank,treatment)
        check(reference is None or reference==bank,"different serial banks")
        reference=bank
        samples=[json.loads(line) for line in (folder/"samples.jsonl").read_text().splitlines()]
        before,after=(json.loads((folder/(k+".json")).read_text()) for k in ("before","after"))
        peak,pending=check_budget(samples,before,after,spec["pending_limit"],spec["last_slot_min"])
        print("sampled peak pending",peak,"pending refusals",pending)
        pressure=[r for r in rows if r["phase"]=="pressure"]
        for name,result in breakdown(pressure,spec,pressure_seconds).items():
            if name=="all":
                continue
            group=[r for r in pressure if long_prompt(r["id"])==(name=="extended")]
            print("pass",name,"delivered",result["accepted"],"timely",result["timely"],
                  "longest consecutive refusals",longest_refusal_run(group))
        pooled[setting].extend(pressure)
    for extended in (False,True):
        same=[[r for r in pooled[b] if long_prompt(r["id"])==extended] for b in (0,treatment)]
        print("matched","extended" if extended else "short",paired(*same,specs[0]))
    for setting,rows in pooled.items():
        groups=breakdown(rows,specs[setting],pressure_seconds*len(folders)//2)
        for name,result in groups.items():
            print("pressure minimum" if reservation else "pressure budget",setting,name,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reservation",action="store_true")
    parser.add_argument("model",type=Path)
    parser.add_argument("library",type=Path)
    parser.add_argument("folders",nargs="+",type=Path)
    args=parser.parse_args()
    compare(args.model,args.library,args.folders,args.reservation)
