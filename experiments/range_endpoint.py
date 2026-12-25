"""Fixed-rank punctuation refit using observed, cross-backend failures only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_continuations as probe, range_continuation_eval as audit
from experiments import range_growth as growth
from experiments.range_retention import BACKENDS,read,results,r


def panels():
    return dict(starts=[(i,8,True) for i in range(192,208)],
                lengths=[(i,n,True) for n in (16,17) for i in range(8)],
                both=[(i,16+i%2,True) for i in range(208,224)])


def select(groups,required):
    train=set(groups["repair"])
    known=set(groups["preserve"])
    excluded=set().union(*(groups[k] for k in ("hidden","disagree","unstable")))
    if (train&known or excluded&(train|known) or len(train)!=len(groups["repair"])
            or len({c for c,k in train})!=len(train)):
        raise ValueError("ambiguous decision")
    guards=set()
    for c in set.union(*(set(required[b]) for b in BACKENDS)):
        y=growth.answer(c)
        for k in (y.rfind(","),len(y)-1):
            if (c,k) in known:
                guards.add((c,k))
    if not guards or {growth.answer(c)[k] for c,k in train}!={",","]"}:
        raise ValueError("missing replay or target class")
    return sorted(train),sorted(guards)


def design(a):
    spec,reports,versions,cases,entries,payload=probe.prepare(a)
    if (a.directory/"tokens.txt").read_bytes()!=payload:
        raise ValueError("probe input mismatch")
    groups=audit.evaluate(a,spec,reports,versions,cases,entries)
    if read(a.directory/"audit.json")!=json.loads(json.dumps(groups)):
        raise ValueError("probe audit mismatch")
    latest=sum(spec["fresh"].values(),[])
    required={}
    for b in BACKENDS:
        keep=set(spec["required"][b])
        for arm in ("base","parent","child"):
            keep |= results(read(a.growth/f"{b}-{arm}.json"),latest)
        for j,(panel,_) in enumerate(spec["history"]):
            keep |= results(read(a.growth/f"{b}-history{j}.json"),panel)
        required[b]=sorted(keep)
    train,guards=select(groups,required)
    fresh=panels()
    held=sum(fresh.values(),[])
    if (len(train)!=72 or len({r.prompt(*c) for c in cases+held})!=416
            or set(c for c,k in train+guards)-set(cases)
            or max(len(growth.answer(c)) for c in held)>=96):
        raise ValueError("unexpected split or generation budget")
    previous=set(spec["previous_repairs"])|{c for c,k in spec["train"]}
    return dict(parent=versions[-1],history=spec["history"]+[(latest,spec["max_fresh"])],
                train=train,guards=guards,required=required,previous_repairs=sorted(previous),
                disagreements=groups["disagree"],fresh=fresh,max_fresh=96,
                opening_controls=groups["nonpunctuation"]["shared_start_errors"],
                rule="Retain all prior successes per backend. Complete every old and new repair. "
                     "Keep all fresh base and parent successes and gain in each group on both devices.")


def fit(a,spec):
    data=growth.encode(a,spec)
    a.dest.mkdir(parents=True)
    (a.dest/"protocol.json").write_text(json.dumps(spec))
    (a.dest/"input.txt").write_bytes(data)
    print("punctuation",len(spec["train"]),"replay",len(spec["guards"]),flush=True)
    raw=subprocess.check_output([a.build/"slie-fit",a.model,a.dest/"endpoint.slie",
        "--refit-tokens","--rectified-replay",
        "--pack-prefixes" if spec.get("pack_prefixes") else "--pack-replay","--dual-precision",
        "--parent",a.growth/"growth.slie","--protect-last",str(len(spec["guards"]))],input=data)
    stats=dict(line.split("\t") for line in raw.decode().splitlines())
    (a.dest/"fit.json").write_text(json.dumps(stats))
    print(stats,flush=True)


def arguments(*,early=False,digits=False):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    if digits:
        p.add_argument("--pack-prefixes",action="store_true")
        p.add_argument("--ninth",type=Path,default=Path("runs/early/full"))
    if early or digits:
        p.add_argument("--eighth",type=Path,default=Path("runs/endpoint/full"))
        p.add_argument("--probe",action="store_true",help="compare supplied prefixes against generation")
    for key,default in dict(root="runs/chat-mixed",work="runs/range-retention/full",previous="runs/range-start/copy",
                            joint="runs/joint-range/full",sixth="runs/intermediate",growth="runs/growth/full",
                            directory="runs/range-prefixes",model="models/qwen.gguf",build="build").items():
        p.add_argument("--"+key,type=Path,default=Path(default))
    p.add_argument("--action",choices=("fit","cpu","metal","audit"),required=True)
    return p.parse_args()


if __name__=="__main__":
    a=arguments()
    spec=design(a)
    a.dest=a.destination
    if a.action=="fit":
        fit(a,spec)
    else:
        from experiments.range_endpoint_eval import run
        run(a,spec)
