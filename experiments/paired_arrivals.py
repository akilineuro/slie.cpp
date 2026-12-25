"""Check alternating builds against a common HTTP reference, including rejected offers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.arrival_load import on_time, long_prompt, gaps
from experiments.http_load import quantiles
from experiments.audit_arrivals import audit, by_length
from experiments.traffic import check_build, misses, backlog
from experiments.duration_sweep import windows


def outcome(row, config):
    if row["status"] == 429:
        return "rejected"
    if row["status"] != 200:
        raise ValueError("unknown HTTP outcome")
    return "on_time" if on_time(row,config) else "late"


def matched_rows(original, candidate):
    config = original["config"]
    if candidate["config"] != config:
        raise ValueError("unmatched workload")
    for i,(a,b) in enumerate(zip(original["rows"],candidate["rows"],strict=True)):
        if a["id"]!=i or b["id"]!=i:
            raise ValueError("offer order changed")
        group = "long" if config["mixed"] and long_prompt(i) else "short"
        yield group, a, b


def transitions(original, candidate):
    config = original["config"]
    result = {"short":Counter(), "long":Counter()}
    for group,a,b in matched_rows(original,candidate):
        result[group][outcome(a,config)+"_to_"+outcome(b,config)] += 1
    return result


def paired_latency(original, candidate):
    """Candidate minus original for each matched offer after the output audit."""
    config = original["config"]
    limits = {"first":config["first_ms"], "completion":config["complete_ms"],
              "worst_gap":config.get("gap_ms")}
    buckets = {label:{k:[] for k in limits} for label in ("short","long")}
    offered = Counter()
    for group,a,b in matched_rows(original,candidate):
        offered[group] += 1
        if a["status"] != 200 or b["status"] != 200:
            continue
        bucket = buckets[group]
        bucket["first"].append((a["first"],b["first"]))
        bucket["completion"].append((a["elapsed"],b["elapsed"]))
        # A single visible chunk has no measurable inter-chunk interval.
        if "visible" in a and "visible" in b:
            left,right = gaps(a),gaps(b)
            if left and right:
                bucket["worst_gap"].append((max(left),max(right)))

    result = {}
    for label, count in offered.items():
        result[label] = {"offered":count}
        for key, pairs in buckets[label].items():
            delta = [y-x for x,y in pairs]
            metric = dict(matched=len(pairs), faster=sum(d<0 for d in delta),
                          slower=sum(d>0 for d in delta),
                          delta_ms=quantiles(delta) if delta else None)
            limit = limits[key]
            if limit is not None:
                metric.update(recovered=sum(y*1000<=limit<x*1000 for x,y in pairs),
                              newly_late=sum(x*1000<=limit<y*1000 for x,y in pairs))
            result[label][key] = metric
    return result


def validate_builds(reference, samples):
    if not samples or len(samples)%2:
        raise ValueError("expected complete pairs")
    original = reference["build"]["engine_sha256"]
    candidate = samples[1]["build"]["engine_sha256"]
    if candidate == original:
        raise ValueError("expected distinct engine builds")
    check_build(reference,reference)
    for i,sample in enumerate(samples):
        expected = original if i%4 in (0,3) else candidate
        check_build(sample,dict(build=dict(reference["build"],engine_sha256=expected)))
        if sample["config"] != samples[0]["config"]:
            raise ValueError("workload changed across repeats")
    return original,candidate


def window_report(data, size, minimum):
    if not 0<minimum<=1:
        raise ValueError("expected minimum in (0,1]")
    if type(data.get("peak_rss_bytes")) is not int or data["peak_rss_bytes"]<=0:
        raise ValueError("missing RSS")
    batches=windows(data,size)
    fractions={k:min(w["classes"][k]["on_time"]/w["classes"][k]["offered"] for w in batches)
               for k in batches[0]["classes"]}
    peak,drain=backlog(data)
    duration=max(data["elapsed"],len(data["rows"])/data["config"]["rate"])
    return dict(worst_fraction=fractions,passed=min(fractions.values())>=minimum,
                peak_outstanding=peak,drain_ms=drain,windows=batches,
                timely_per_second=data["summary"]["on_time"]/duration)


def compare(reference, samples, window_requests=None, minimum=.95):
    original,candidate = validate_builds(reference,samples)
    audit(reference,reference)
    if len({json.dumps(s["rows"],sort_keys=True) for s in [reference,*samples]})!=len(samples)+1:
        raise ValueError("duplicate request log")
    runs=[]
    pairs=[]
    latency=[]
    for i,data in enumerate(samples):
        s = audit(data,reference)
        runs.append(dict(arm="original" if i%4 in (0,3) else "candidate",
                         completed=s["completed"],on_time=s["on_time"],misses=misses(data),
                         by_length=by_length(data,latency=True),first_p95_ms=s["first_ms"]["p95"],
                         output_tps=s["tokens_per_second"],rss_bytes=data["peak_rss_bytes"]))
        if window_requests is not None:
            runs[-1]["duration"]=window_report(data,window_requests,minimum)
        if i%2:
            a,b = samples[i-1],data
            if i%4==3:
                a,b = b,a
            pairs.append(transitions(a,b))
            latency.append(paired_latency(a,b))
    result=dict(original=original,candidate=candidate,runs=runs,pairs=pairs,paired_latency=latency)
    if window_requests is not None:
        result.update(window_requests=window_requests,minimum=minimum,
                      candidate_windows_pass=all(r["duration"]["passed"] for r in runs
                                                 if r["arm"]=="candidate"))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("samples",type=Path,nargs="+",help="execution order, original first then reverse each pair")
    parser.add_argument("--window-requests",type=int)
    parser.add_argument("--minimum",type=float,help="minimum on-time fraction per class and window (default .95)")
    args=parser.parse_args()
    if args.minimum is not None and args.window_requests is None:
        parser.error("--minimum requires --window-requests")
    print(json.dumps(compare(json.loads(args.reference.read_text()),
                             [json.loads(p.read_text()) for p in args.samples],
                             args.window_requests,.95 if args.minimum is None else args.minimum),indent=2))
