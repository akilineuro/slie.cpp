"""Replay the four-slot overload schedule with a native pending token limit."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.overload import Engine, PUBLIC, measure, peak_rss_bytes, plan


def specification(model,library,budget,minimum=0):
    if budget not in (0,512):
        raise ValueError("expected control or 512 pending positions")
    if minimum not in (0,256) or (minimum and budget!=512):
        raise ValueError("reservation trial requires 256 private tokens and a 512 token budget")
    return dict(plan(model,library,4), pending_limit=budget,last_slot_min=minimum,
                trial_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def run(model,out,budget,minimum=0):
    out.mkdir(mode=0o700,exist_ok=False)
    with Engine(model,backend="metal",q8=False,public_prefix=PUBLIC,slots=4096,
                concurrency=8,queue_limit=4,pending_limit=budget,last_slot_min=minimum) as engine:
        spec=specification(model,engine._lib._name,budget,minimum)
        (out/"plan.json").write_text(json.dumps(spec,indent=2))
        asyncio.run(measure(engine,spec,out))
        (out/"peak.json").write_text(json.dumps(peak_rss_bytes()))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),*map(int,sys.argv[4:]))
