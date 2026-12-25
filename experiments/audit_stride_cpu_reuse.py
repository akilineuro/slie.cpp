"""Reconstruct CPU query work and compare actual retries with full resubmission."""
import json
from pathlib import Path
from statistics import mean
import sys

from stride_cpu_reuse import spec,ORDER,check,mixed,r
from audit_stride_retry import grade,assess
from experiments.token_traces import vocabulary


def inspect_attempt(attempt,length,keep,pieces):
    raw,ids,prompt,cached = attempt
    check(1<=len(ids)<=16 and (prompt,cached)==(length,keep),"length or cache accounting")
    output = bytearray()
    for pos,token in enumerate(ids,1):
        check(type(token) is int and token in pieces,"unknown token")
        stop,piece = pieces[token]
        if not stop:
            output.extend(piece)
        check((stop or pos==16 or b"\n" in output)==(pos==len(ids)),"termination")
    check(output.hex()==raw,"token bytes")
    return bytes(output),length-keep+len(ids)-1


def audit(out):
    check(spec()==r.read(out/"plan.json"),"changed inputs")
    tasks = list(mixed.tasks())
    lengths = list(map(len,r.encode([q for *_,q in tasks])))
    runs = [r.read(out/f"{i}.json") for i in range(len(ORDER))]
    pieces = vocabulary(r.BUILD/"slie",r.MODEL,{token for run in runs for row in run["rows"]
                    for _,ids,_,_ in row["attempts"] for token in ids})
    times = [[],[]]
    reference = None
    for reuse,run in zip(ORDER,runs,strict=True):
        check(run["ns"]>0 and run["capacity"]==2048 and run["bytes_per_token"]==24576,"settings")
        rows = sorted(run["rows"],key=lambda row:row["i"])
        check([row["i"] for row in rows]==list(range(96)),"prompt coverage")
        normalized = []
        work = cached = total = hits = correct = accepted = 0
        for row,t,length in zip(rows,tasks,lengths,strict=True):
            attempts = row["attempts"]
            raw,size = inspect_attempt(attempts[0],length,0,pieces)
            work += size
            retry = b"\n" in raw and assess(t,raw)=="wrong"
            check(len(attempts)==1+int(retry),"retry decision")
            use = False
            if retry:
                total += 1
                keep = length-1 if reuse and len(attempts[0][1])<16 else 0
                candidate,size = inspect_attempt(attempts[1],length,keep,pieces)
                hits += keep>0
                cached += keep
                work += size
                use = assess(t,candidate)=="match"
                if use:
                    raw = candidate
                    accepted += 1
            line,sep,_ = raw.partition(b"\n")
            check(row["accepted"] is use and row["line"]==(line+sep).hex(),"selection drift")
            correct += grade(t,line+sep)
            normalized.append((row["line"],use,[a[:3] for a in attempts]))
        check(run["processed"]==work,"processed positions")
        if reference is None:
            reference = normalized
        else:
            check(reference==normalized,"retry changed tokens or outputs")
        times[reuse].append(run["ns"]/1e9)
        print(json.dumps(dict(reuse=reuse,seconds=times[reuse][-1],processed=work,cached=cached,
                              retries=total,hits=hits,accepted=accepted,correct=correct)))
    print(json.dumps(dict(means=list(map(mean,times)),saving=1-mean(times[1])/mean(times[0]))))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
