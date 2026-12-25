"""Check response identity, HTTP deadline failures and fit overlap before reporting timing."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import replay_contention as trial
from replay_contention import SECOND, check, due, quota
from audit_admission_http import account
from audit_rollout_http import client_times, p95, vocabulary
from audit_bounded_replay import memory


def fit_result(mode, work, expected, config):
    if mode=="idle":
        check(work is None,"unexpected trainer")
        return {}
    check(mode in ("serial","parallel") and work is not None,"missing trainer")
    report=dict(work["report"])
    if mode=="parallel":
        check(report.pop("replay_lanes",None)==str(config["threads"]),"incorrect lanes")
    check(report==expected["fit"] and work["digest"]==expected["digest"],"different learned update")
    start,end=config["window"]
    check(config["fit_start"]<=work["begin"]<=start<end<=work["end"],"comparison window outside fit")
    rss,footprint=memory(work["memory"])
    return dict(seconds=round((work["end"]-work["begin"])/SECOND,3),rss=rss,footprint=footprint)


def native(data,refs,pieces,config):
    ids=[i for i,row in enumerate(refs) if len(row)==8]
    check(len(ids)>=8,"reference coverage")
    events=defaultdict(list)
    pending=set()
    requests=data["requests"]
    pos=clock=peak=0
    length=config["length"]
    for begin,end,batch,state in data["ticks"]:
        while pos<len(requests) and requests[pos][1]<=begin:
            i,start,finish=requests[pos]
            check(clock<=start<=finish<=begin and i not in pending and i not in events,"admission clock")
            clock=finish
            pending.add(i)
            pos+=1
        check(clock<=begin<=end and len(pending)<=config["limit"],"tick clock or limit")
        clock=end
        peak=max(peak,len(pending))
        check(len(set(e[0] for e in batch))==len(batch),"duplicate event")
        for i,token,raw,finish,cached,n in batch:
            check(i in pending and n==len(events[i])+1<=quota(i) and cached==length,"invalid stream")
            check(token==refs[ids[i%len(ids)]][n-1] and pieces[token]==(False,bytes.fromhex(raw)),
                  "token or piece drift")
            check(finish==("length" if n==quota(i) else None),"finish mismatch")
            events[i].append((end,raw))
            if finish:
                pending.remove(i)
        active,queued,resident,reserved=state
        check(active+queued==len(pending) and min(active,queued)>=0 and
              length<=resident<=reserved<=config["slots"],"cache or request accounting")
    metrics=data["metrics"]
    check(pos==len(requests) and not pending and metrics["healthy"] and
          metrics["active"]==metrics["queued"]==metrics["cancelled"]==0 and
          metrics["reserved"]==metrics["resident"]==length and metrics["hits"]-data["hits"]==pos*length,
          "incomplete drain")
    return events,peak


def window(results, config, start, end):
    indices=[i for i in range(config["total"]) if start<=due(i,config["rate"])<end]
    samples=[results[i] for i in indices if i in results]
    check(samples,"no completions")
    stats={k:round(p95([s[k] for s in samples])/1e6,2) for k in ("first","complete","worst_gap")}
    timely=sum(s["first"]<=config["first_ms"]*1_000_000 and
               s["complete"]<=config["completion_ms"]*1_000_000 for s in samples)
    return dict(offers=len(indices),accepted=len(samples),timely=timely,**stats)


def paired_stages(rows, config):
    """Mean elapsed milliseconds at identical arrivals completed in every run."""
    start, end = config["window"]
    shared = {i for i in range(config["total"]) if start <= due(i, config["rate"]) < end}
    for row in rows:
        shared.intersection_update(row)
    check(shared and len(rows) == len(config["order"]), "missing paired streams")
    stages = []
    for row in rows:
        sums = {k: sum(row[i][k] for i in shared) for k in ("client", "dispatch", "engine", "delivery")}
        sums["after_first"] = sum(row[i]["complete"] - row[i]["first"] for i in shared)
        sums["total"] = sum(sums.values())
        check(sums["total"] == sum(row[i]["complete"] for i in shared), "elapsed time mismatch")
        stages.append(dict(count=len(shared), **{k: round(v / len(shared) / 1e6, 2) for k, v in sums.items()}))
    return stages


def audit(data,refs,pieces,config,expected):
    fit=fit_result(data["mode"],data["work"],expected,config)
    accepted,stats=account(data,config)
    events,peak=native(data,refs,pieces,config)
    starts={i:start for i,start,_ in data["requests"]}
    timings={i:client_times(data["clients"][i],starts[i],events[i],due(i,config["rate"])) for i in accepted}
    check(all(data["clients"][i]["usage"]["prompt_tokens"]==config["length"]+26 for i in accepted),
          "prompt shape")
    whole=window(timings,config,0,1+due(config["total"]-1,config["rate"]))
    check(whole["timely"]==stats["both"],"deadline mismatch")
    if fit:
        work=data["work"]
        fit["overlapping_tokens"]=sum(work["begin"]<=at<work["end"] for seq in events.values() for at,_ in seq)
        check(fit["overlapping_tokens"]>0,"no serving during fit")
    return dict(mode=data["mode"],peak=peak,tokens=sum(map(len,events.values())),fit=fit,whole=whole,
                common=window(timings,config,*config["window"])), timings


def main(out):
    config=trial.spec()
    check(json.loads((out/"plan.json").read_text())==json.loads(json.dumps(config)),"inputs changed")
    refs=json.loads((out/"reference.json").read_text())
    pieces=vocabulary("build/slie",trial.MODEL,{x for row in refs for x in row})
    expected=json.loads((trial.FIXTURE/"result.json").read_text())
    summaries, rows = [], []
    for i,mode in enumerate(config["order"]):
        data=json.loads((out/f"{i}.json").read_text())
        check(data["mode"]==mode,"wrong order")
        summary, timings = audit(data,refs,pieces,config,expected)
        summaries.append(summary)
        rows.append(timings)
    for summary, stages in zip(summaries, paired_stages(rows, config), strict=True):
        print(json.dumps(dict(summary, paired_ms=stages)), flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
