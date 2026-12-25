"""Compare dispatch counts, output tokens and scores across two Metal builds."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine

WATCH=(0,13,64,300,10000,151645)
# Decoder count, prompt lengths, temperature, expected command count with joining.
CASES=((3,[26],0,2),(4,[20],0,1),(6,[26],0,1),(12,[26]*3,0,1),
       (4,[63]*4,0,1),(5,[63]*4,0,2),(8,[26],.6,2),(8,[26,7],0,2))


def trace(engine,decoders,lengths,temp):
    prefix=" hello"*128
    old=[engine.submit(prefix+" test",3) for _ in range(decoders)]
    def step(keys):
        result=engine.tick(watch=WATCH)
        if [e.id for e in result]!=keys or any(e.cached_tokens!=128 for e in result):
            raise ValueError("dispatch mismatch")
        return [[e.token,e.piece.hex(),e.finish,e.generated,list(e.logits)] for e in result]
    first=step(old)
    new=[engine.submit(prefix+" blue"*length,1,temperature=temp,seed=23+i) for i,length in enumerate(lengths)]
    before=engine.metal_profile(True)
    second=step(old+new)
    after=engine.metal_profile(False)
    last=step(old)
    s=engine.stats()
    if s["active"] or s["queued"] or s["resident"]!=128 or s["reserved"]!=128:
        raise ValueError("incomplete drain")
    return after[0]-before[0],first+second+last


def collect(model,check=False):
    result={}
    for fmt in ("fp32","bf16","int8","int4"):
        with Engine(model,backend="metal",kv_format=fmt,public_prefix=" hello"*128,
                    slots=2048,concurrency=24) as e:
            result[fmt]=[trace(e,n,lengths,temp) for n,lengths,temp,_ in CASES]
    if check:
        for fmt,rows in result.items():
            for case,(commands,events) in zip(CASES,rows,strict=True):
                if commands!=case[-1] or len(events)!=3*case[0]+len(case[1]):
                    raise ValueError((fmt,case,commands))
                if not all(math.isfinite(v) for e in events for v in e[-1]):
                    raise ValueError("invalid score")
    else:
        print(json.dumps(result,allow_nan=False))


def compare(paths,model):
    def child(path):
        env=dict(os.environ,SLIE_LIBRARY=str(path.resolve()))
        return json.loads(subprocess.check_output([sys.executable,__file__,"--collect",model],env=env,timeout=250))
    a,b=map(child,paths)
    for fmt in a:
        peak=0
        for case,(n,ref),(m,trial) in zip(CASES,a[fmt],b[fmt],strict=True):
            if n!=2 or m!=case[-1]:
                raise ValueError((fmt,case,n,m))
            for x,y in zip(ref,trial,strict=True):
                diff=max(abs(u-v) for u,v in zip(x[-1],y[-1],strict=True))
                if x[:-1]!=y[:-1] or not math.isfinite(diff) or diff>.05 or (m==2 and diff):
                    raise ValueError((fmt,case,x,y,diff))
                peak=max(peak,diff)
        print(fmt,"peak absolute score delta",peak,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="--check":
        collect(sys.argv[2],True)
    elif sys.argv[1]=="--collect":
        collect(sys.argv[2])
    else:
        compare(list(map(Path,sys.argv[1:3])),sys.argv[3])
