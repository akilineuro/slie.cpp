"""Compare steady arrivals and bursts on matched workers in reversed order."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.audit_arrivals import audit, by_length
from experiments.duration_sweep import windows
from experiments.first_stages import stages, describe
from experiments.traffic import backlog, check_build, misses


def plan(configs):
    """Every block changes arrival shape, then worker width, then reverses."""
    if not configs or len(configs)%6:
        raise ValueError("expected complete six-run blocks")
    settings = None
    shapes = []
    for config in configs:
        c = config.copy()
        width = c.pop("burst", 1)
        active = c.pop("active")
        if (not c.get("trace_delivery") or not c.get("trace_ticks") or not c.get("mixed")
                or c.get("replicas") != 1 or settings is not None and settings != c):
            raise ValueError("expected matched single-worker traces")
        settings = c
        shapes.append((width, active))
    burst, narrow = shapes[1]
    wide = shapes[2][1]
    block = [(1,narrow),(burst,narrow),(burst,wide)]
    if burst <= 1 or not 1 <= narrow < wide <= 64 or shapes != (block+block[::-1])*(len(shapes)//6):
        raise ValueError("expected reversed order and a wider worker")
    return settings


def sample(run, size, minimum):
    c = run["config"]
    by_class = by_length(run,latency=True)
    groups = windows(run,size)
    records = stages(run)
    for label, stats in by_class.items():
        subset = [r for r in records if r["long"] == (label=="long")]
        stats["stages"] = describe(subset,c["first_ms"]) if subset else None
        rates = [w["classes"][label]["on_time"]/w["classes"][label]["offered"] for w in groups]
        stats["worst_window"] = min(rates)
    peak,drain = backlog(run)
    return dict(burst=c.get("burst",1), active=c["active"], on_time=run["summary"]["on_time"],
                timely_per_second=run["summary"]["on_time"]/max(run["elapsed"],len(run["rows"])/c["rate"]),
                rss=run["peak_rss_bytes"],peak=peak,drain_ms=drain,misses=misses(run),
                classes=by_class,passed=all(s["worst_window"]>=minimum for s in by_class.values()))


def compare(ref,runs,size,minimum):
    if not 0 < minimum <= 1 or ref.get("build",{}).get("schema") != 2:
        raise ValueError("need serving source identity and a valid target")
    settings = plan([run["config"] for run in runs])
    audit(ref,ref)
    seen = set()
    for run in [ref,*runs]:
        check_build(run,ref)
        audit(run,ref)
        times = tuple(r["elapsed"] for r in run["rows"])
        if times in seen:
            raise ValueError("repeated timings")
        seen.add(times)
    results = [sample(run,size,minimum) for run in runs]
    groups = {}
    for r in results:
        groups.setdefault((r["burst"],r["active"]),[]).append(r)
    summary = [dict(burst=b,active=a,passed=all(r["passed"] for r in group),
                    worst_timely_per_second=min(r["timely_per_second"] for r in group),
                    peak_rss_bytes=max(r["rss"] for r in group))
               for (b,a),group in groups.items()]
    return dict(config=settings,build=ref["build"],window_requests=size,minimum=minimum,
                workers=summary,samples=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("runs",type=Path,nargs="+")
    p.add_argument("--window-requests",type=int,default=48)
    p.add_argument("--minimum",type=float,default=.95)
    args = p.parse_args()
    print(json.dumps(compare(json.loads(args.reference.read_text()),[json.loads(p.read_text()) for p in args.runs],
                             args.window_requests,args.minimum),indent=2,allow_nan=False))
