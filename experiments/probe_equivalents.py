"""Offline comparison of exact and enumerated answers against independent expression proofs."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.probe_cost import line_probe
from experiments.region_transfer import PAIRS, ROOT, BASE, SCOPE, Engine, ContractScope, select, save, measure, summary
from experiments.scoped_release import vocab
from slie_cpp.deployment import _Check

NAMES = ("reduce_willow", "map_pebble", "join_poppy")


def groups():
    return {label:[vocab.Task(name+"__"+t.name.split("__")[1],a,b,t.target)
                   for name in NAMES for t in vocab.training()[39:42]]
            for label,(a,b) in PAIRS.items()}


def matches(probe,trace):
    state = _Check()
    for i,(_,piece,finish) in enumerate(trace,1):
        data = bytes.fromhex(piece)
        final = bool(finish) or i==probe.max_tokens or (probe.first_line and b"\n" in data)
        if not state.accept(probe,data,final):
            return False
        if final:
            return True
    raise ValueError("truncated trace")


def compare(batch,entry):
    correct = set(summary(batch,entry)["passed"])
    tally = Counter()
    for t in batch:
        trace = entry["traces"][t.name]
        ok = t.name in correct
        tally["verified" if ok else "unverified"] += 1
        probe = line_probe(t)
        for key,p in (("single",replace(probe,alternatives=())),("multiple",probe)):
            passed = matches(p,trace)
            data = b"".join(bytes.fromhex(h) for _,h,_ in trace)
            reference = any(data.startswith(a) and not data[len(a):].strip(b"\n")
                            for a in (p.expected,*p.alternatives))
            if passed!=reference or (passed and not ok):
                raise ValueError("incorrect acceptance")
            tally[key] += int(passed)
    return tally


def run(source,out):
    tasks = groups()
    model = ROOT/"models/qwen.gguf"
    with model.open("rb") as stream:
        identity = hashlib.file_digest(stream,"sha256").hexdigest()
    candidate = json.loads((source/"candidate.json").read_text())
    digest = candidate["digest"]
    if candidate["parent"]!=BASE or candidate["scope"]!=SCOPE:
        raise ValueError("different training scope")
    table = ContractScope.from_prompts(identity,digest,SCOPE,
             [t.prompt for batch in tasks.values() for t in batch[:3]])
    out.mkdir()
    save(out/"plan.json",dict(model=identity,adapter=digest,scope=SCOPE,release=False,
        inputs=[dict(prompt=t.prompt,answers=[a.decode() for a in (p.expected,*p.alternatives)])
                for batch in tasks.values() for t in batch for p in (line_probe(t),)]))
    results = {}
    for backend in ("metal","cpu"):
        scores = {}
        with Engine(model,backend=backend,concurrency=24,slots=2048,
                    kv_format="bf16" if backend=="metal" else "fp32") as worker:
            slot = worker._stage(source/"local.slie",digest,BASE)
            for label,batch in tasks.items():
                handle = select(table,identity,digest,slot,label,batch)
                entry = measure(worker,handle,batch)
                save(out/f"{backend}-{label}.json",entry)
                scores[label] = compare(batch,entry)
        results[backend] = scores
        print(backend,sum(scores.values(),Counter()),flush=True)
    save(out/"results.json",results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    run(args.source,args.out)
