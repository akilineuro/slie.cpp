"""Check balanced Metal half-page trials against a shared output reference."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_arrivals import audit, by_length
from experiments.traffic import check_build, misses
from experiments.tick_trace import analyze


def validate(reference, samples):
    expected = reference["config"].copy()
    if (expected.pop("decode_prefill_budget") != 0 or expected["backend"] != "metal"
            or not all(expected[k] for k in ("mixed","trace_ticks","trace_delivery"))
            or expected["gap_ms"] is None or expected["prefill_budget"]):
        raise ValueError("need uncapped mixed Metal reference with delivery traces")
    if not samples or len(samples)%4:
        raise ValueError("expected full balanced blocks")
    expected["rate"] = samples[0]["config"]["rate"]
    for i,sample in enumerate(samples):
        settings = sample["config"].copy()
        cap = settings.pop("decode_prefill_budget")
        if type(cap) is not int or cap != (0,32,32,0)[i%4] or settings!=expected:
            raise ValueError("mismatched settings or run order")


def report(reference, samples):
    validate(reference,samples)
    audit(reference,reference)
    observed = set()
    result = []
    for data in [reference,*samples]:
        if "build" not in data:
            raise ValueError("build identity required")
        check_build(data,reference)
        key = json.dumps(data["rows"],sort_keys=True)
        if key in observed:
            raise ValueError("duplicate sample")
        observed.add(key)
        summary = audit(data,reference)
        detail = analyze(data)
        totals = detail["totals"]
        if "overlap" not in totals or "outside" not in totals:
            raise ValueError("missing command timing coverage")
        cap = data["config"]["decode_prefill_budget"]
        mixed = [t for worker in data["ticks"] for t in worker if t["decode"] and t["prefill"]]
        if not mixed or (cap and any(t["prefill"]>cap for t in mixed)):
            raise ValueError("missing or excessive mixed work")
        result.append(dict(cap=cap,on_time=summary["on_time"],failures=misses(data),
                           by_length=by_length(data,latency=True),output_tps=summary["tokens_per_second"],
                           worst_gap_ms=summary["worst_gap_ms"],mixed=detail["classes"]["mixed"],
                           peak_mixed_prompt=max(t["prefill"] for t in mixed),totals=totals))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("runs",type=Path,nargs="+",help="repeat control, half, half, control in order")
    args = parser.parse_args()
    print(json.dumps(report(json.loads(args.reference.read_text()),
                            [json.loads(p.read_text()) for p in args.runs]),indent=2,allow_nan=False))
