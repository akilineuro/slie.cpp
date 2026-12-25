"""Post-hoc probe of two repetitions at 79 and the only seven-target repair."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.range_ablation import restore,ev,joint,r,WATCH,read,validate
from experiments.range_decisions import fork

CASES = [(78,8,True),(79,8,True),(7,12,True)]


def pair(parent,child):
    bracket = restore(parent,child)
    digit = restore(parent,child,22)
    width,_,rank = struct.unpack_from("<III",child,8)
    end = 120+width*rank*4
    buf = bytearray(bracket[:-32])
    for i in range(120,end):
        if child[i]!=digit[i]:
            if bracket[i]!=child[i]:
                raise ValueError("overlapping components")
            buf[i]=digit[i]
    buf[56:88] = hashlib.sha256(b"restore-pair-v1/"+bracket[-32:]+digit[-32:]).digest()
    return bytes(buf)+hashlib.sha256(buf).digest()


def probe(a,spec):
    ev.check(a,spec)
    parent = (a.previous/"copy.slie").read_bytes()
    child = (a.dest/"joint.slie").read_bytes()
    variants = [restore(parent,child),pair(parent,child)]
    prefix = r.chat_prompt([dict(role="system",content=r.SYSTEM)],generation=False)
    panel = []
    with tempfile.TemporaryDirectory() as tmp,r.Engine(a.model,backend=a.action,
            kv_format="bf16" if a.action=="metal" else "fp32",public_prefix=prefix,
            public_prefix_special=True,slots=4096,concurrency=16) as engine:
        for j,raw in enumerate(variants):
            path = Path(tmp)/f"probe{j}.slie"
            path.write_bytes(raw)
            v = engine._stage(path,raw[-32:].hex(),raw[88:120].hex())
            rows = r.evaluate(engine,v,CASES,watch=WATCH)
            for row in rows:
                validate(row,48)
            panel.append(rows)
            if not engine._retire(v):
                raise RuntimeError("failed to retire")
    report = []
    for old,new in zip(*panel,strict=True):
        change = fork(old["trace"],new["trace"])
        if change:
            j = change["position"]
            x,y = old["trace"][j][1],new["trace"][j][1]
            change["max_other_change"] = max(abs(a-b) for token,a,b in zip(WATCH,x,y,strict=True) if token!=22)
        report.append(dict(start=old["start"],before=old["text"],after=new["text"],
                           correct=[old["ok"],new["ok"]],first_change=change))
    return report


if __name__=="__main__":
    a = joint.arguments()
    if a.action not in joint.BACKENDS:
        raise ValueError("choose cpu or metal")
    spec = joint.design(a)
    a.dest = a.destination
    print(json.dumps(probe(a,spec),allow_nan=False))
