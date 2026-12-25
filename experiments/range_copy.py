"""Offline first-value repair with complete replay of earlier range successes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_retention as prior
from experiments import range_retention_eval as audit

r = prior.r
read = prior.read
history = (r.cases(),prior.seq.fresh(),prior.fresh())


def fresh():
    return [(i,8,True) for i in range(64,96)] + [(i,n,True) for n in (4,12) for i in range(8)]


def design(a):
    spec = prior.design(a)
    audit.identity(a,spec)
    previous = audit.summary(a,spec)
    required = {}
    witnesses = []
    for backend in prior.BACKENDS:
        arm = previous["reports"][backend]
        if arm["lost"] or arm["fresh_lost"]:
            raise ValueError("prior success missing")
        good = set()
        for label,panel in zip(("history","more","child"),history,strict=True):
            rows = read(a.work/f"{backend}-{label}.json")
            good |= prior.results(rows,panel)
        required[backend] = sorted(good)
        # Both backends must have emitted start+1 in place of start.
        witnesses.append({case for case,row in zip(history[-1][:16],rows[:16],strict=True)
                          if row["text"].startswith(f"[{case[0]+1}, ") and row["finish"]=="stop"})
    if witnesses[0]!=witnesses[1] or len(witnesses[0])!=14:
        raise ValueError("unmatched opening failures")
    keep = set.union(*(set(x) for x in required.values()))
    panel = fresh()
    if keep&witnesses[0] or set(panel)&set(sum(history,[])) or len(set(panel))!=len(panel):
        raise ValueError("overlapping splits")
    return dict(train=sorted(witnesses[0]),protect=sorted(keep),required=required,fresh=panel,
                rule="preserve historical and both fresh controls per backend, improve full answers "
                     "on new starts and lengths, and correct every witnessed opening")


def encode(a,spec):
    tasks = spec["train"]+spec["protect"]
    texts = [t for i,n,h in tasks for t in (r.prompt(i,n,h),str(list(range(i,i+n)))+"<|im_end|>")]
    data = "".join(t.encode().hex()+"\n" for t in texts).encode()
    encoded = subprocess.check_output([a.build/"slie","tokenize-batch",a.model,"--special"],input=data)
    ids = [list(map(int,line.split())) for line in encoded.splitlines()]
    positive,guards = [],[]
    for case,x,y in zip(tasks,ids[::2],ids[1::2],strict=True):
        if y[-2:]!=[60,151645]:
            raise ValueError("unexpected end of list")
        if case in spec["train"]:
            i = case[0]
            if y[:4]!=[58,15+i//10,15+i%10,11]:
                raise ValueError("unexpected opening")
            positive.append([len(x),*x,*y[:3]])
            guards.append([len(x)+3,*x,*y])
        else:
            guards.append([len(x),*x,*y])
    data = "".join(" ".join(map(str,line))+"\n" for line in positive+guards).encode()
    return data,len(guards)


def fit(a,spec):
    a.output.mkdir(parents=True)
    (a.output/"protocol.json").write_text(json.dumps(spec))
    data,count = encode(a,spec)
    (a.output/"input.txt").write_bytes(data)
    print("replay sequences",count,flush=True)
    raw = subprocess.check_output([a.build/"slie-fit",a.model,a.output/"copy.slie","--extend-sequence",
            "--parent",a.work/"child.slie","--dual-precision","--protect-last",str(count),
            "--recompute-logits"],input=data)
    stats = dict(line.split("\t") for line in raw.decode().splitlines())
    (a.output/"fit.json").write_text(json.dumps(stats))
    print(stats,flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--root",type=Path,default=Path("runs/chat-mixed"))
    parser.add_argument("--work",type=Path,default=Path("runs/range-retention/full"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--action",choices=("fit","cpu","metal","audit"),default="fit")
    a = parser.parse_args()
    a.source,a.out,a.dest = a.root/"first.jsonl",a.root/"repair",a.root/"sequence"
    return a


if __name__=="__main__":
    a = arguments()
    spec = design(a)
    if a.action=="fit":
        fit(a,spec)
    else:
        from experiments.range_copy_eval import run
        run(a,spec)
