"""Audit paired loopback delivery traces against uninstrumented writes."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_arrivals import audit,by_length
from experiments.traffic import check_build
from experiments.tick_trace import analyze


def validate(samples):
    if not samples or len(samples)%2:
        raise ValueError("incomplete timing pairs")
    settings=samples[0]["config"].copy()
    settings.pop("trace_delivery",None)
    if not settings.get("trace_ticks"):
        raise ValueError("worker traces required")
    for i,s in enumerate(samples):
        config=s["config"].copy()
        traced=config.pop("trace_delivery",False)
        if type(traced) is not bool or config!=settings:
            raise ValueError("mismatched timing workload")
        if i%2 and traced==samples[i-1]["config"].get("trace_delivery",False):
            raise ValueError("each pair needs one trace and one control")


def report(ref,samples):
    validate(samples)
    audit(ref,ref)
    seen=set()
    result=[]
    for data in [ref,*samples]:
        check_build(data,ref)
        signature=json.dumps(data["rows"],sort_keys=True)
        if signature in seen:
            raise ValueError("duplicate timing record")
        seen.add(signature)
        if data is ref:
            continue
        s=audit(data,ref)
        detail=analyze(data)
        gaps=detail["missed_intervals"]
        traced=data["config"].get("trace_delivery",False)
        if traced:
            for m in gaps:
                if abs(m["native_gap_ms"]+sum(m["stage_change_ms"].values())-m["gap_ms"])>1e-5:
                    raise ValueError("delivery interval does not reconcile")
        result.append(dict(traced=traced,completed=s["completed"],on_time=s["on_time"],
                           classes=by_length(data),output_tps=s["tokens_per_second"],
                           gap_p95_ms=s["gap_ms"]["p95"] if s["gap_ms"] else None,
                           streams_late=s["gap_misses"],affected_ticks=detail["affected_ticks"],
                           stage_ms=detail["stage_ms"],misses=gaps))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("samples",type=Path,nargs="+",help="execution order with one trace per pair")
    a=p.parse_args()
    print(json.dumps(report(json.loads(a.reference.read_text()),[json.loads(f.read_text()) for f in a.samples]),
                     indent=2,allow_nan=False))
