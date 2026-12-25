"""Replay saved version assignments, stream overlap, cache accounting and latencies."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import slice_stream as trial
from experiments.slice_stream import (read,check,digest,identity,verify_tokens,PROMPTS,
    KEYS,TOTAL,CLIENTS,ACTIVE,CYCLE,SWITCH,RETIRE,LIMIT)


def percentile(values,p):
    return sorted(values)[math.ceil(len(values)*p)-1]


def check_window(rows,at,version,stats):
    live=[row for row in rows if row["submit"]<at<row["times"][-1]]
    check(len(live)==stats["active"]+stats["queued"] and
          all(row["version"]==version for row in live),"wrong pinned version")
    check(stats["active"] and stats["queued"],"missing active or waiting work")
    decoding=sum(r["times"][0]<at for r in live)
    check(0<decoding<=stats["active"],"no decoding stream across boundary")
    return decoding,stats["queued"]


def audit(data,mode,refs):
    rows=data["rows"]
    ticks=data["ticks"]
    check(len(rows)==TOTAL and len({r["request"] for r in rows})==TOTAL,"request count")
    check(len(data["transitions"])==(len(KEYS) if mode=="worker" else 0),"switch count")
    check(data["initial"]["hits"]==0 and data["initial"]["resident"]==64,"bad start")
    end=ticks[-1]
    check(end["reserved"]==end["resident"]==64 and end["hits"]==TOTAL*64 and
          not any(end[k] for k in ("active","queued","pending_prefill")),"cache drain")
    check(0<end["at"]<=data["duration"]<math.inf,"bad duration")
    first=[]
    finish=[]
    gaps=[]
    emitted={}
    completed={}
    changed=0
    previous=0
    for i,r in enumerate(rows):
        cycle,offset=divmod(i,CYCLE)
        key=KEYS[cycle] if mode=="worker" and SWITCH<=offset<RETIRE else "base"
        index=i%len(PROMPTS)
        check(r["prompt"]==index and r["version"]==key,"misrouted prompt")
        source=refs[key][index]
        n=LIMIT-i%7
        check(len(r["events"])==len(r["times"])==n,"bad stream length")
        for j,event in enumerate(r["events"]):
            check(event[:2]==source[j][:2] and event[2]==("length" if j==n-1 else None),
                  "wrong emitted token or stop")
        changed+=source[:n]!=refs["base"][index][:n]
        times=r["times"]
        check(previous<=r["submit"]<times[0] and all(a<b for a,b in zip(times,times[1:])),
              "unordered timestamps")
        previous=r["submit"]
        for t in times:
            emitted.setdefault(t,set()).add(key)
        completed[times[-1]]=completed.get(times[-1],0)+1
        first.append(times[0]-r["submit"])
        finish.append(times[-1]-r["submit"])
        gaps.extend(b-a for a,b in zip(times,times[1:]))
    last=done=hits=0
    for tick in ticks:
        t=tick["at"]
        check(last<t and tick["admitted"]==min(CLIENTS+done,TOTAL),"admission stall")
        check(rows[tick["admitted"]-1]["submit"]<=t and
              (tick["admitted"]==TOTAL or rows[tick["admitted"]]["submit"]>=t),"admission time")
        done+=completed.get(t,0)
        check(tick["active"]+tick["queued"]==tick["admitted"]-done and
              0<=tick["active"]<=ACTIVE and 0<=tick["queued"]<=CLIENTS,"request accounting")
        check(64<=tick["resident"]<=tick["reserved"]<=tick["capacity"]==2048 and
              tick["bytes_per_token"]==end["bytes_per_token"] and
              hits<=tick["hits"]<=tick["admitted"]*64,"cache budget")
        hits=tick["hits"]
        last=t
    check(done==TOTAL and set(emitted)<=set(t["at"] for t in ticks),"unmatched events")
    windows=[]
    for cycle,tr in enumerate(data["transitions"]):
        key=KEYS[cycle]
        start,ready,a,b=[tr[k] for k in ("start","ready","activate","retire")]
        i=cycle*CYCLE
        check(key==tr["key"] and rows[i+CLIENTS-1]["submit"]<=start<ready<=a<b and
              rows[i+SWITCH-1]["submit"]<=a<=rows[i+SWITCH]["submit"] and
              rows[i+RETIRE-1]["submit"]<=b<=rows[i+RETIRE]["submit"],"bad transition")
        stage_ticks=sum(start<t<ready for t in emitted)
        mixed=sum(key in versions and "base" in versions for versions in emitted.values())
        check(stage_ticks and mixed,"no overlap")
        windows.append(dict(activate=check_window(rows,a,"base",tr["activate_stats"]),
                            retire=check_window(rows,b,key,tr["retire_stats"]),
                            stage_ticks=stage_ticks,mixed=mixed,stage_ms=(ready-start)*1000))
    check((changed>0)==(mode=="worker"),"no distinguishing answers")
    return dict(streams=TOTAL,tokens=len(gaps)+TOTAL,changed=changed,windows=windows,
                first_p95_ms=1000*percentile(first,.95),finish_p95_ms=1000*percentile(finish,.95),
                gap_p95_ms=1000*percentile(gaps,.95),worst_gap_ms=1000*max(gaps),
                tokens_s=(len(gaps)+TOTAL)/data["duration"],peak_rss_mib=data["peak_rss_bytes"]/2**20,
                peak_resident=max(t["resident"] for t in ticks),
                peak_reserved=max(t["reserved"] for t in ticks),bytes_per_token=end["bytes_per_token"])


def run(build,model,library,root,out):
    reference=read(out,"reference")
    check(reference["spec"]==identity(build,model,library,root),"reference changed")
    verify_tokens(build,model,reference["refs"])
    for mode in ("worker","baseline"):
        data=read(out,mode)
        check(data["spec"]==read(out,mode+"-plan")==dict(mode=mode,driver=digest(trial.__file__),
              reference=digest(out/"reference.json"),clients=CLIENTS,active=ACTIVE,
              cycle=CYCLE,switch=SWITCH,retire=RETIRE),"plan changed")
        print(mode,json.dumps(audit(data,mode,reference["refs"])))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
