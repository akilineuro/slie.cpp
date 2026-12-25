"""Separate wrong starts from later range failures by supplying one or two oracle values."""
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.range_retention import BACKENDS, fresh, r, read, design, arguments
from experiments.range_retention_eval import identity

# Qwen single digit and punctuation tokens. Verify with the local model below.
WATCH = (58,11,60,220,*range(15,25))


def opening(i,count):
    return str(list(range(i,i+count)))[:-1] if count else ""


def inputs(a,panel):
    texts = ["[",",","]"," ",*map(str,range(10))]
    for i,n,h in panel:
        p = r.prompt(i,n,h)
        texts.extend([p,str(list(range(i,i+n))),p+opening(i,1),p+opening(i,2)])
    data = "".join(t.encode().hex()+"\n" for t in texts).encode()
    encoded = subprocess.check_output([a.build/"slie","tokenize-batch",a.model,"--special"],input=data)
    ids = [list(map(int,line.split())) for line in encoded.splitlines()]
    if ids[:len(WATCH)]!=[[x] for x in WATCH] or len(ids)!=len(texts):
        raise ValueError("unexpected vocabulary")
    targets = {}
    for j,case in enumerate(panel):
        pos = len(WATCH)+4*j
        prompt,answer,first,second = ids[pos:pos+4]
        if first!=prompt+answer[:3] or second!=prompt+answer[:7] or not set(answer)<=set(WATCH):
            raise ValueError("opening changed prompt IDs")
        targets[case] = answer
    return targets


def classify(targets,trace):
    if len(trace)<3:
        raise ValueError("missing first value")
    for j,(wanted,step) in enumerate(zip(targets,trace)):
        token,scores = step
        if token!=wanted:
            if (token not in WATCH or wanted not in WATCH or len(scores)!=len(WATCH)
                    or not all(map(math.isfinite,scores)) or scores[WATCH.index(token)]!=max(scores)):
                raise ValueError("unexpected winner")
            return dict(position=j,expected=wanted,actual=token,
                        gap=scores[WATCH.index(token)]-scores[WATCH.index(wanted)])
    raise ValueError("expected a witnessed mismatch")


def collect(a,backend):
    stats = identity(a,design(a))
    panel = fresh()[:16]
    targets = inputs(a,panel)
    expected = read(a.work/f"{backend}-child.json")[:16]
    public = r.chat_prompt([dict(role="system",content=r.SYSTEM)],generation=False)
    with r.Engine(a.model,backend=backend,kv_format="bf16" if backend=="metal" else "fp32",
                  public_prefix=public,public_prefix_special=True,slots=4096,concurrency=16) as engine:
        child = engine._stage(a.work/"child.slie",stats["adapter_id"],stats["parent_id"])
        decisions = {}
        for count in (0,1,2):
            jobs = {engine._submit(child,r.prompt(*c)+opening(c[0],count),48,special=True):c for c in panel}
            text = {c:bytearray() for c in panel}
            traces = {c:[] for c in panel}
            while jobs:
                for event in engine.tick(watch=WATCH):
                    case = jobs[event.id]
                    if event.cached_tokens!=64 or event.generated!=len(traces[case])+1:
                        raise RuntimeError("bad cache or token order")
                    text[case].extend(event.piece)
                    traces[case].append((event.token,event.logits))
                    if event.finish:
                        del jobs[event.id]
                        i,n,_ = case
                        output = opening(i,count)+text[case].decode()
                        row = dict(text=output,finish=event.finish,ok=event.finish=="stop" and r.correct(i,output,n))
                        if not count:
                            if any(expected[i-48][key]!=value for key,value in row.items()):
                                raise RuntimeError("free response drifted")
                            row["error"] = classify(targets[case],traces[case])
                        decisions.setdefault(i,{})[count] = row
        if not engine._retire(child):
            raise RuntimeError("adapter remained active")
    return decisions


if __name__=="__main__":
    args = arguments()
    if args.action not in BACKENDS:
        raise SystemExit("choose --action cpu or metal")
    print(json.dumps(collect(args,args.action),allow_nan=False))
