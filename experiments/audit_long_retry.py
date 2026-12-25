"""Audit cache lifetimes, work accounting and matched-history score drift."""
import json
import math
from pathlib import Path
import sys

from long_retry import check,plan,r,PREFIX,FORMATS,WATCH
from experiments.token_traces import vocabulary
from long_retry import mixed
from audit_stride_retry import grade


def trace(rows,pieces,size,cached,base=False,limit=8,prefix=PREFIX):
    check((len(rows)==2 if base else 1<=len(rows)<=limit),"trace length")
    for pos,(token,raw,finish,hit,prompt,scores) in enumerate(rows,1):
        check(type(token) is int and token in pieces,"token ID")
        stop,piece = pieces[token]
        reason = "stop" if stop else "length" if pos==limit else None
        check(finish==reason and (bool(reason)==(not base and pos==len(rows))) and
              raw==("" if stop else piece.hex()),"token metadata")
        check(hit==cached and prompt==prefix+size,"cache count")
        check(len(scores)==len(WATCH) and all(math.isfinite(x) for x in scores),"scores")


def drift(a,b):
    deltas = []
    for pos,(left,right) in enumerate(zip(a,b),1):
        deltas.extend(abs(x-y) for x,y in zip(left[-1],right[-1],strict=True))
        if left[0]!=right[0]:
            break
    return dict(matched_inputs=pos,first_changed=pos if left[0]!=right[0] else None,
                max_abs=max(deltas),mean_abs=math.fsum(deltas)/len(deltas))


def accounting(data,size,backend):
    before,active,after,final = data["stats"]
    page = 16 if backend=="cpu" else 64
    allocated = lambda n: PREFIX+((n+page-1)//page)*page
    for state in (before,active,after,final):
        check(not state["queued"] and not state["pending_prefill"] and
              state["resident"]<=state["reserved"]<=state["capacity"] and
              state["bytes_per_token"]==before["bytes_per_token"]>0,"allocation")
    for state in (before,after,final):
        check(not state["active"] and state["resident"]==state["reserved"]==PREFIX,"did not drain")
    check(active["active"]==1 and active["reserved"]==allocated(size+7) and
          active["resident"]==allocated(size+1),"active reservation")
    for a,b,positions,shared in ((before,active,size+1,PREFIX),
          (active,after,len(data["retry"]),0),(after,final,size+len(data["direct"])-1,PREFIX)):
        check(b["processed"]-a["processed"]==positions and b["hits"]-a["hits"]==shared,"work mismatch")
    check(data["direct_ns"]>0 and data["reuse_ns"]>0,"timings")


def audit(backend,out):
    spec = plan(backend)
    check(r.read(out/"plan.json")==spec,"input drift")
    banks = {(fmt,n):r.read(out/f"{fmt}-{n}.json") for fmt in FORMATS for n in spec["sizes"]}
    pieces = vocabulary(r.BUILD/"slie",r.MODEL,{e[0] for data in banks.values()
                         for label in ("base","retry","direct") for e in data[label]})
    tasks = list(mixed.tasks())
    labels = {}
    for n,prompt in zip(spec["sizes"],spec["prompts"],strict=True):
        task, = [t for t in tasks if prompt.endswith(t[-1])]
        labels[n] = task
    for (fmt,n),data in banks.items():
        accounting(data,n,backend)
        trace(data["base"],pieces,n,PREFIX,True)
        trace(data["direct"],pieces,n,PREFIX)
        trace(data["retry"],pieces,n,PREFIX+n-1)
        fp = banks["fp32",n]
        def first_line(key):
            text = b"".join(bytes.fromhex(event[1]) for event in data[key])
            line,sep,_ = text.partition(b"\n")
            return line+sep
        direct,retry = first_line("direct"),first_line("retry")
        print(json.dumps(dict(backend=backend,format=fmt,length=PREFIX+n,
              bytes_per_token=data["stats"][0]["bytes_per_token"],
              reuse_ms=data["reuse_ns"]/1e6,direct_ms=data["direct_ns"]/1e6,
              tokens=len(data["retry"]),line_match=direct==retry,
              correct=[grade(labels[n],text) for text in (direct,retry)],reuse=drift(data["direct"],data["retry"]),
              compression=drift(fp["direct"],data["direct"]),
              base_compression=drift(fp["base"],data["base"]))))


if __name__=="__main__":
    audit(sys.argv[1],Path(sys.argv[2]))
