"""Probe the complete canonical answer for every development prompt."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_growth as growth,range_growth_eval as audit
from experiments.range_retention import BACKENDS,r
from experiments.range_decisions import TEXT


def prepare(a):
    a.source,a.out,a.dest = a.root/"first.jsonl",a.root/"repair",a.root/"sequence"
    spec = growth.design(a)
    a.dest = a.growth
    stats = audit.check(a,spec)
    reports = {b:audit.score(a,spec,b) for b in BACKENDS}
    cases = sum([rows for rows,limit in spec["history"]],[])+sum(spec["fresh"].values(),[])
    if len(cases)!=len(set(cases)) or len(cases)!=368:
        raise ValueError("unexpected development panel")
    inputs = [text for c in cases for text in (r.prompt(*c),growth.answer(c),r.prompt(*c)+growth.answer(c))]
    data = "".join(t.encode().hex()+"\n" for t in inputs).encode()
    raw = subprocess.check_output([a.build/"slie","tokenize-batch",a.model,"--special"],input=data)
    ids = [list(map(int,line.split())) for line in raw.splitlines()]
    lines,entries = [],[]
    for i,(c,x,y,z) in enumerate(zip(cases,ids[::3],ids[1::3],ids[2::3],strict=True)):
        if not x or x+y!=z or "".join(TEXT[t] for t in y)!=growth.answer(c):
            raise ValueError("noncanonical tokenization")
        lines.append(" ".join(map(str,[len(x),*z]))+"\n")
        offsets = [k for k,t in enumerate(y) if t in (11,60)]
        if len(offsets)!=c[1] or offsets[-1]!=len(y)-1:
            raise ValueError("expected one punctuation decision per integer")
        entries.extend((i,len(x)+k,c,k,y[k]) for k in offsets)
    versions = ["base",stats["parent_id"],stats["adapter_id"]]
    return spec,reports,versions,cases,entries,"".join(lines).encode()


def collect(a,payload,backend):
    flags = ["--metal-bf16"] if backend=="metal" else []
    raw = subprocess.check_output([a.build/"slie","probe-sequences",a.model,*flags,
        "--watch","11","--watch","60",a.sixth/"rectified/joint.slie",a.growth/"growth.slie"],input=payload)
    with (a.directory/f"{backend}.tsv").open("xb") as stream:
        stream.write(raw)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    for key,default in dict(root="runs/chat-mixed",work="runs/range-retention/full",previous="runs/range-start/copy",
                            joint="runs/joint-range/full",sixth="runs/intermediate",growth="runs/growth/full",
                            model="models/qwen.gguf",build="build").items():
        p.add_argument("--"+key,type=Path,default=Path(default))
    p.add_argument("--action",choices=("prepare","cpu","metal","audit"),required=True)
    return p.parse_args()


def main(a):
    spec,reports,versions,cases,entries,payload = prepare(a)
    path = a.directory/"tokens.txt"
    if a.action=="prepare":
        a.directory.mkdir(parents=True)
        path.write_bytes(payload)
        print(len(cases),"prompts",len(entries),"positions per version")
        return
    if path.read_bytes()!=payload:
        raise ValueError("input changed")
    if a.action in BACKENDS:
        collect(a,payload,a.action)
    else:
        from experiments.range_continuation_eval import evaluate
        print(json.dumps(evaluate(a,spec,reports,versions,cases,entries),indent=2))


if __name__=="__main__":
    main(arguments())
