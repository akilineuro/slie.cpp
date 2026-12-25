"""Rank mixed prompt and decode steps without double counting shared batches."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_arrivals import audit
from experiments.first_stages import stages
from experiments.traffic import check_build
from experiments.http_load import quantiles


def buckets(run,late):
    groups=defaultdict(list)
    rows={r["id"]:r for r in run["rows"] if r["status"]==200}
    for worker in run["ticks"]:
        for t in worker:
            if not t["prefill"] or not t["decode"]:
                continue
            ends={i for i,n,_ in t["events"] if n==1}
            ids={i for i,n in t["chunks"]}
            if (not ends<=ids or len(ids)!=len(t["chunks"])
                    or sum(n for _,n in t["chunks"])!=t["prefill"]):
                raise ValueError("unmatched prompt work")
            # Output-head work is only needed for finishing prompts.
            shape=tuple(sorted((n,i in ends) for i,n in t["chunks"])),t["decode"]
            long={i for i in ids if rows[i]["prompt_tokens"]>=256}
            groups[shape].append((t["native_return"]-t["begin"],long,long&late,t.get("commands")))
    return groups


def stats(batch):
    times=[t for t,_,_,_ in batch]
    return dict(steps=len(batch),native_ms=sum(times)*1000,
                distribution_ms=quantiles(times) if times else None,
                commands=None if any(c is None for _,_,_,c in batch) else sum(c for _,_,_,c in batch),
                long_participations=sum(len(s) for _,s,_,_ in batch),
                late_long_participations=sum(len(s) for _,_,s,_ in batch),
                late_long_step_ms=1000*sum(t for t,_,s,_ in batch if s))


def compare(ref,runs):
    if not ref.get("build") or len(runs)<2:
        raise ValueError("need reference build and repeated runs")
    audit(ref,ref)
    groups=[]
    seen=set()
    for run in runs:
        check_build(run,ref)
        if run["config"]!=runs[0]["config"]:
            raise ValueError("different workload or scheduler")
        audit(run,ref)
        signature=tuple(r["elapsed"] for r in run["rows"])
        if signature in seen or signature==tuple(r["elapsed"] for r in ref["rows"]):
            raise ValueError("duplicate sample")
        seen.add(signature)
        records=stages(run)
        groups.append(buckets(run,{r["id"] for r in records if r["missed"]}))
    samples=[]
    for chunks,decode in sorted(set().union(*groups)):
        batches=[g.get((chunks,decode),[]) for g in groups]
        samples.append(dict(chunks=chunks,decoders=decode,matched=all(batches),
                            overall=stats(sum(batches,[])),runs=[stats(v) for v in batches]))
    samples.sort(key=lambda s:-s["overall"]["native_ms"])
    return dict(build=ref["build"],config=runs[0]["config"],shapes=samples,
                total=stats([row for g in groups for batch in g.values() for row in batch]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("samples",type=Path,nargs="+")
    a=p.parse_args()
    print(json.dumps(compare(json.loads(a.reference.read_text()),
                             [json.loads(f.read_text()) for f in a.samples]),indent=2,allow_nan=False))
