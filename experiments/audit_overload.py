"""Reconcile scheduled HTTP offers with native work and serial output."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.overload import BANK, PHASES, offers, plan
from experiments.arrival_load import gaps, on_time, long_prompt
from experiments.http_load import quantiles

REASONS = ("rejected_dispatch","rejected_queue","rejected_pending","rejected_other")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def output(row):
    return tuple(row[k] for k in ("digest","prompt_tokens","cached","count"))


def validate(rows, refs):
    check([r["id"] for r in refs]==list(range(BANK)) and
          all(r["status"]==200 for r in refs),"invalid serial bank")
    for ref in refs:
        gaps(ref)
        check(ref["visible"] and 0<=ref["lag"]<=ref["elapsed"]<math.inf and
              0<ref["count"]<=(4,8,12)[ref["id"]%3] and
              ref["cached"]==(64 if ref["id"]%2==0 else 0) and
              ref["prompt_tokens"]>ref["cached"],"invalid reference usage")
    for row, offer in zip(rows,offers(),strict=True):
        check(tuple(row[k] for k in ("index","phase","offset","id"))==offer,"schedule mismatch")
        check(row["status"] in (200,429) and 0<=row["lag"]<=row["elapsed"]<math.inf,
              "invalid response")
        if row["status"]==429:
            check(set(row)=={"index","phase","offset","id","lag","elapsed","status"},
                  "refusal contains output")
        else:
            gaps(row)
            check(row["visible"] and output(row)==output(refs[row["id"]]),
                  f"serial mismatch at offer {row['index']}")


def reconcile(rows,before,after,samples,limit):
    good = [r for r in rows if r["status"]==200]
    expected = dict(accepted=len(good),rejected=len(rows)-len(good),cancelled=0,
                    processed=sum(r["prompt_tokens"]-r["cached"]+r["count"]-1 for r in good),
                    hits=sum(r["cached"] for r in good))
    for k,n in expected.items():
        check(after[k]-before[k]==n,f"incorrect {k} delta")
    # Archives from before tenant accounting contain only the original reasons.
    reasons = (*REASONS, "rejected_tenant") if "rejected_tenant" in before else REASONS
    prev = before
    for s in [before,*samples,after]:
        check(s["healthy"] and s["rejected"]==sum(s[k] for k in reasons)
              and all(s[k]>=prev[k] for k in (*expected,*reasons)),"counter mismatch")
        check(0<=s["active"]<=s["peak_active"]<=8 and 0<=s["queued"]<=limit
              and 64<=s["resident"]<=s["reserved"]<=s["capacity"]==4096
              and 0<=s.get("jobs",0)<=8+limit,"capacity exceeded")
        prev=s
    for s in (before,after):
        check(s["active"]==s["queued"]==s["pending_prefill"]==0 and
              s["resident"]==s["reserved"]==64,"not drained")
    return {**expected,**{k:after[k]-before[k] for k in reasons}}


def phase_result(rows,spec,seconds):
    good = [r for r in rows if r["status"]==200]
    bad = [r for r in rows if r["status"]==429]
    timely = sum(on_time(r,spec) for r in good)
    def p95(group,k):
        return quantiles([r[k] for r in group])["p95"] if group else None
    return dict(offered=len(rows),accepted=len(good),refused=len(bad),timely=timely,
                long_admitted=sum(long_prompt(r["id"]) for r in good),
                timely_pct=round(100*timely/len(rows),2),admitted_per_s=len(good)/seconds,
                first_ms=p95(good,"first"),complete_ms=p95(good,"elapsed"),
                refusal_ms=p95(bad,"elapsed"),max_lag_ms=round(1000*max(r["lag"] for r in rows),2))


def audit(folder,spec):
    def read(name):
        return json.loads((folder/(name+".json")).read_text())
    check(read("plan")==spec,"plan or provenance changed")
    rows,refs=read("rows"),read("reference")
    validate(rows,refs)
    samples=[json.loads(line) for line in (folder/"samples.jsonl").read_text().splitlines()]
    check(len(samples)==121 and all(i/2<=s["at"]<math.inf and ("rss" in s)==(i%4==0)
          for i,s in enumerate(samples)),"sample coverage")
    totals=reconcile(rows,read("before"),read("after"),samples,spec["queue"])
    phases={p:phase_result([r for r in rows if r["phase"]==p],spec,d) for p,d,_ in PHASES}
    memory=[round(s["rss"]/2**20,2) for s in samples if "rss" in s]
    boundary=sum(d for _,d,_ in PHASES[:2])
    tail=max(r["offset"]+r["elapsed"] for r in rows if r["phase"]=="pressure")
    print(folder,totals,flush=True)
    for p,result in phases.items():
        print(p,result)
    print("sample peaks",{k:max(s[k] for s in samples) for k in ("queued","active","jobs","reserved")},
          "RSS MiB first/max/last/process peak",memory[0],max(memory),memory[-1],round(read("peak")/2**20,2),
          "last pressure response after rate drop (s)",round(tail-boundary,3))
    return list(map(output,refs)),rows


if __name__=="__main__":
    model,library,*directories=map(Path,sys.argv[1:])
    check(len(directories) in (2,4),"supply runs for queues 4,24 and optionally 24,4")
    check(len({p.resolve() for p in directories})==len(directories),"duplicate run")
    base=json.loads(json.dumps(plan(model,library,4)))
    reference=None
    pooled={4:[],24:[]}
    for folder,queue in zip(directories,(4,24,24,4)):
        bank,rows=audit(folder,dict(base,queue=queue))
        check(reference is None or reference==bank,"different serial banks")
        reference=bank
        pooled[queue].extend(rows)
    for queue,rows in pooled.items():
        print("queue",queue,"total",len(rows),"streams",sum(r["status"]==200 for r in rows))
        for phase,duration,_ in PHASES:
            group=[r for r in rows if r["phase"]==phase]
            print("pooled",phase,phase_result(group,base,duration*len(directories)//2))
