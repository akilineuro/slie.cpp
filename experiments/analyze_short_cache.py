"""Reconcile native cache counters, traces, latency and paired coding outcomes."""
from pathlib import Path
import json
import math
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.short_cache import setup,MODES,ORDERS
from experiments.formula_holdout import compare,audit_answers


def validate(spec,event,i,mode):
    rows = event["rows"]
    if (event["mode"]!=mode or event["repeat"]!=i or set(rows)!=set(spec["rendered"])
            or not 0<event["ms"]<math.inf or not 0<event["warm_ms"]<math.inf):
        raise ValueError("sweep drift")
    hits = positions = 0
    for p,r in rows.items():
        text = p if mode=="direct" else spec["rendered"][p]
        cached = spec["hits"][p] if mode=="cached" else 0
        if (r["prompt"]!=spec["lengths"][text] or r["hit"]!=cached or
                not 0<r["first"]<=r["end"]<=event["ms"]):
            raise ValueError("invalid request accounting")
        hits += cached
        positions += r["prompt"]-cached+len(r["generated"])-1
    before,after = event["before"],event["after"]
    pin = len(spec["examples"])*64 if mode=="cached" else 0
    for stats in (before,after):
        if (stats["capacity"]!=spec["slots"] or stats["reserved"]!=pin or stats["resident"]!=pin
                or any(stats[k] for k in ("pending_prefill","active","queued"))):
            raise ValueError("pool did not drain")
    if after["processed"]-before["processed"]!=positions or after["hits"]-before["hits"]!=hits:
        raise ValueError("native work mismatch")
    return positions


def differences(a,b):
    return [p for p in a if any(a[p][k]!=b[p][k] for k in ("raw","generated"))]


def analyze(build,model,source,fit,out):
    spec,_ = setup(build,model,source,fit)
    if json.loads((out/"plan.json").read_text())!=json.loads(json.dumps(spec)):
        raise ValueError("plan drift")
    events = [json.loads(line) for line in (out/"sweeps.jsonl").read_text().splitlines()]
    order = [(i,mode) for i,modes in enumerate(ORDERS) for mode in modes]
    for e,(i,mode) in zip(events,order,strict=True):
        e["positions"] = validate(spec,e,i,mode)
    checked = audit_answers(build/"slie",model,[e["rows"] for e in events])
    baseline = events[0]["rows"]
    results = {}
    for mode in MODES:
        runs = [e for e in events if e["mode"]==mode]
        first = runs[0]["rows"]
        if any(differences(first,e["rows"]) for e in runs[1:]):
            raise ValueError("repeat changed tokens")
        def p95(k):
            samples = sorted(r[k] for e in runs for r in e["rows"].values())
            return samples[math.ceil(.95*len(samples))-1]
        results[mode] = dict(first_p95=p95("first"),end_p95=p95("end"),ms=mean(e["ms"] for e in runs),
            sweeps=[e["ms"] for e in runs],positions=runs[0]["positions"],
            prompt=sum(r["prompt"] for r in first.values()),hits=sum(r["hit"] for r in first.values()),
            scores={s:compare(g,baseline,first) for s,g in spec["groups"].items()})
    diff = differences(events[1]["rows"],events[2]["rows"])
    r,c = results["retrieval"],results["cached"]
    saved = r["ms"]-c["ms"]
    quality = all(r["scores"][k]["wins"] for k in spec["goals"]) and sum(
        len(v["losses"]) for v in r["scores"].values())<=spec["losses"]
    return dict(results=results,checked=checked,changed=diff,quality_pass=quality,
        cache_pass=not diff and saved>0,warm_ms=events[0]["warm_ms"],
        matched=sum(x>0 for x in spec["hits"].values()),
        faster=sum(a>b for a,b in zip(r["sweeps"],c["sweeps"],strict=True)),
        saved_pct=100*saved/r["ms"],release=False)


if __name__=="__main__":
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
