"""Independently verify parent factor embedding and protected prefix scores."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import subprocess


def factors(path):
    raw=path.read_bytes()
    if raw[:8] not in (b"SLIEPOS1",b"SLIEPOS2") or hashlib.sha256(raw[:-32]).digest()!=raw[-32:]:
        raise ValueError("expected intact positive head")
    h,v,r,scale=struct.unpack_from("<IIIf",raw,8)
    if not 0<r<=min(h,v,32) or scale!=r or len(raw)!=152+4*(h+v)*r:
        raise ValueError("unexpected factor dimensions")
    return raw,h,v,r


def embedded(parent,child):
    old,h,v,r=factors(parent)
    new,h2,v2,r2=factors(child)
    if (h,v)!=(h2,v2) or r2<=r or old[24:56]!=new[24:56] or old[-32:]!=new[88:120]:
        raise ValueError("wrong parent")
    a=120+4*h*r
    b=120+4*h*r2
    if old[120:a]!=new[120:a]:
        raise ValueError("parent projection changed")
    added={}
    for j in range(v):
        start=b+4*j*r2
        previous=old[a+4*j*r:a+4*(j+1)*r]
        if new[start:start+4*r]!=previous:
            raise ValueError("parent output changed")
        extra=struct.unpack_from("<"+"f"*(r2-r),new,start+4*r)
        for k,value in enumerate(extra):
            if not value:
                continue
            if value!=1 or k in added or j in added.values() or any(previous):
                raise ValueError("non-disjoint output")
            added[k]=j
    if len(added)!=r2-r:
        raise ValueError("unmapped new projection")
    return old[-32:].hex(),new[-32:].hex(),sorted(added.values())


def inspect(a):
    parent,child,added=embedded(a.parent,a.child)
    table=[list(map(int,line.split())) for line in a.inputs.read_text().splitlines()]
    if len(table)<=a.repairs or a.repairs<1:
        raise ValueError("invalid training split")
    answer={}
    for mode,flags in (("q8",[]),("float",["--float-body","--float-output"])):
        cmd=[a.cli,"explain-sequences",a.model,*flags,*(x for i in added for x in ("--watch",str(i))),
             a.parent,a.child]
        text=subprocess.check_output(cmd,input=a.inputs.read_text(),text=True,timeout=600)
        results=iter(csv.DictReader(io.StringIO(text),delimiter="\t"))
        corrected=guarded=0
        for i,ids in enumerate(table):
            for pos in range(ids[0],len(ids)-1):
                _,before,after=block=[next(results) for _ in range(3)]
                if [row["adapter"] for row in block]!=["base",parent,child] or any(
                        (int(row["row"]),int(row["position"]),int(row["target"]))!=(i,pos,ids[pos+1])
                        or not math.isfinite(float(row["nll"])) for row in block):
                    raise ValueError("unmatched position")
                if i<a.repairs:
                    if int(after["predicted"])!=ids[pos+1]:
                        raise ValueError("failed repair")
                    corrected+=before["predicted"]!=after["predicted"]
                else:
                    keys=["predicted","nll","target_after","predicted_after",*("score_"+str(t) for t in added)]
                    if any(before[k]!=after[k] for k in keys):
                        raise ValueError("protected score changed")
                    guarded+=1
        if next(results,None) is not None:
            raise ValueError("unexpected scores")
        answer[mode]=dict(changed_repair_winners=corrected,verified_positions=guarded)
    return dict(parent=parent,child=child,added=added,precision=answer)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("parent","child","inputs"):
        p.add_argument(key,type=Path)
    p.add_argument("--cli",type=Path,default=Path("build/slie"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--repairs",type=int,default=1)
    print(json.dumps(inspect(p.parse_args()),indent=2))
