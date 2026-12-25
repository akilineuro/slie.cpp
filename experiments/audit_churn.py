"""Audit open-loop requests against serial outputs, schedule and native work."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.churn import workload


def check(ok,message):
    if not ok:
        raise ValueError(message)


def p95(values):
    return round(sorted(values)[math.ceil(.95*len(values))-1],3) if values else None


def audit(report):
    a = report["config"]
    refs = report["refs"]
    rows = report["rows"]
    elapsed = report["elapsed"]
    check(len(refs)==8 and all(len(s)==64 and all(c in "0123456789abcdef" for c in s)
                               for s in refs),"invalid serial digests")
    check(math.isfinite(elapsed) and elapsed>0,"invalid duration")
    schedule = workload(a["seconds"],a["rate"],a["extra"])
    admitted, rejected, timely = Counter(),Counter(),Counter()
    first,complete,launch = [],[],[]
    mismatches = 0
    lengths, late = Counter(),Counter()
    for (t,kind,index),row in zip(schedule,rows,strict=True):
        check((row["offset"],row["kind"],row["index"])==(t,kind,index),"unexpected arrival")
        check(t<=row["sent"]+.000001 and row["sent"]<=row["headers"]<=row["end"]<=elapsed,
              "invalid timestamps")
        launch.append((row["sent"]-t)*1000)
        if row["status"]==429:
            check("digest" not in row and "first" not in row,"rejection with output")
            rejected[kind] += 1
            continue
        check(row["status"]==200,"unexpected response")
        admitted[kind] += 1
        if kind!="keep":
            continue
        check(row["headers"]<=row["first"]<=row["end"],"invalid first text")
        first.append((row["first"]-t)*1000)
        complete.append((row["end"]-t)*1000)
        usage = row["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        check(cached==(64 if index%2==0 else 0) and usage["prompt_tokens"]>cached
              and 0<usage["completion_tokens"]<=8
              and usage["total_tokens"]==usage["prompt_tokens"]+usage["completion_tokens"],
              "wrong cache or usage")
        lengths[usage["completion_tokens"]] += 1
        if first[-1]>500 or complete[-1]>1500:
            late[int(t//10)*10] += 1
        if row["digest"]!=refs[index]:
            mismatches += 1
        elif first[-1]<=500 and complete[-1]<=1500:
            timely["hit" if cached else "miss"] += 1

    phases, native,generated = Counter(),Counter(),Counter()
    queue,progress,decode = [],[],[]
    abandoned_inputs = 0
    for job in report["native"]:
        kind = job["kind"]
        native[kind] += 1
        n = job["generated"]
        check(type(n) is int and n>=0,"invalid token count")
        end = job["finished"] if kind=="keep" else job["cancelled"]
        check(0<=job["submitted"]<=end<=elapsed,"invalid native times")
        if kind=="keep":
            generated[n] += 1
            check("cancelled" not in job and 0<=job["queue_ns"]<=(end-job["submitted"])*1e9,
                  "invalid completion")
            queue.append(job["queue_ns"]/1e6)
            continue
        phase = job["phase"]
        check("finished" not in job and phase in ("decode","prefill","queued")
              and (phase=="decode")==bool(n) and 0<=job["progress"]
              and (phase=="prefill" or job["progress"]==0),"invalid cancellation")
        phases[phase] += 1
        if "cancelled_queued" in report["final"]:
            if n:
                check(type(job["private"]) is int and job["private"]>0,"invalid private prompt size")
            abandoned_inputs += job["private"] if n else job["progress"]
        if kind=="prefill":
            progress.append(job["progress"])
        else:
            check(phase=="decode" and n>=2,"early decoder disconnect")
            decode.append(n)
    check(native==admitted and generated==lengths,"native and client results disagree")
    s,peak = report["final"],report["peak"]
    check(s["resident"]==s["reserved"]==64 and s["active"]==s["queued"]==s["pending_prefill"]==0,
          "incomplete drain")
    check(64<=peak["resident"]<=peak["reserved"]<=s["capacity"]==2112
          and 0<=peak["active"]<=a["active"]
          and 0<=peak["queued"]<=a["queue"]+a["active"],"invalid KV or request bounds")
    counted = "cancelled_queued" in s
    if counted:
        check(all(s["cancelled_"+k]==phases[k] for k in ("queued","prefill","decode"))
              and s["cancelled_generated_tokens"]==sum(j["generated"] for j in report["native"]
                                                       if j["kind"]!="keep")
              and s["cancelled_prompt_tokens"]==abandoned_inputs,"native cancellation counters disagree")
    useful = admitted["keep"]+rejected["keep"]
    window = max(elapsed,a["seconds"])
    return dict(seconds=a["seconds"],rate=a["rate"],extra=a["extra"],useful=useful,
                accepted=dict(admitted),rejected=dict(rejected),mismatches=mismatches,
                timely=sum(timely.values()),timely_by_cache=dict(timely),
                late_by_window=dict(late),native_counters_checked=counted,
                cancelled_prompt_tokens=abandoned_inputs if counted else None,
                timely_per_s=round(sum(timely.values())/window,3),drain_s=round(window-a["seconds"],3),
                launch_p95_ms=p95(launch),queue_p95_ms=p95(queue),first_p95_ms=p95(first),
                complete_p95_ms=p95(complete),cancelled=dict(phases),
                partial_prefill_tokens=sum(progress),abandoned_decode_tokens=sum(decode),
                peak=peak,rss_mib=round(report["rss_bytes"]/2**20,1))


def compare(control,extra):
    config = dict(extra["config"],extra=0)
    check(control["config"]==config and extra["config"]["extra"]>0
          and control["refs"]==extra["refs"],"different workload or references")
    return dict(control=audit(control),churn=audit(extra))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control",type=Path)
    p.add_argument("churn",type=Path)
    a = p.parse_args()
    print(json.dumps(compare(json.loads(a.control.read_text()),json.loads(a.churn.read_text())),indent=2))
