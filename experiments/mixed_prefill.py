"""Vary Metal prompt work during decoding, keeping admission limits fixed."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.overload import Engine, PUBLIC, measure, peak_rss_bytes, plan


def specification(model,library,positions):
    if positions!="adaptive" and (type(positions) is not int or positions not in (0,64)):
        raise ValueError("expected default, one page or adaptive")
    return dict(plan(model,library,4),pending_limit=512,last_slot_min=0,
                **options(positions),gap_ms=100,
                trial_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def options(positions):
    return dict(decode_prefill_budget=0 if positions=="adaptive" else positions,
                metal_adaptive_prefill=positions=="adaptive")


def run(model,out,positions):
    out.mkdir(mode=0o700,exist_ok=False)
    with Engine(model,backend="metal",q8=False,public_prefix=PUBLIC,slots=4096,
                concurrency=8,queue_limit=4,pending_limit=512,
                **options(positions)) as engine:
        spec=specification(model,engine._lib._name,positions)
        (out/"plan.json").write_text(json.dumps(spec,indent=2))
        asyncio.run(measure(engine,spec,out))
        (out/"peak.json").write_text(json.dumps(peak_rss_bytes()))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),"adaptive" if sys.argv[3]=="adaptive" else int(sys.argv[3]))
