"""Fixed work comparison with no HTTP queue or training."""
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch
from mixed_final_http import p,chat,LENGTH,check,ORDER

WATCH=(0,13,64,300,10000,151645)
SHAPES=((4,1),(8,2),(16,3),(20,4))


def measure(engine,tasks,n,m):
    dec=[engine.submit(text,6,special=True) for text in tasks[:n]]
    first=engine.tick()
    check([e.id for e in first]==dec and all(not e.finish for e in first),"no decoder prefix")
    samples=[]
    for step in range(4):
        prompts=[engine.submit(t,1,special=True) for t in tasks[n:n+m]]
        before=engine.metal_profile(True)
        begin=perf_counter_ns()
        events=engine.tick(watch=WATCH)
        end=perf_counter_ns()
        after=engine.metal_profile(False)
        check([e.id for e in events]==dec+prompts and all(e.cached_tokens==LENGTH and
              e.prompt_tokens-LENGTH==26 and e.generated==(step+2 if j<n else 1) and
              e.finish==(None if j<n else "length") for j,e in enumerate(events)),"schedule drift")
        samples.append(dict(wall=end-begin,profile=[b-a for a,b in zip(before,after)],
                            scores=[[e.token,*e.logits] for e in events]))
    last=engine.tick()
    check([e.id for e in last]==dec and all(e.finish=="length" for e in last),"drain")
    s=engine.stats()
    check(not s["active"] and not s["queued"] and s["reserved"]==s["resident"]==LENGTH,"page leak")
    return samples


def run(paths,out):
    public,tasks=chat.prompts(LENGTH)
    slots=LENGTH+64*chat.N
    with ExitStack() as stack:
        engines=[]
        for path in paths:
            with patch.dict(os.environ,SLIE_LIBRARY=str(path.resolve())):
                e=stack.enter_context(p.Engine(p.MODEL,backend="metal",public_prefix=public,
                   public_prefix_special=True,slots=slots,kv_bytes=slots*p.FORMATS["fp32"],
                   kv_format="fp32",concurrency=chat.N))
            check(Path(e._lib._name).samefile(path),"build mismatch")
            engines.append(e)
            measure(e,tasks,*SHAPES[0])
        for n,m in SHAPES:
            samples=[measure(engines[i],tasks,n,m) for i in ORDER]
            with (out/f"{n}-{m}.json").open("x") as f:
                json.dump(samples,f,allow_nan=False)


def audit(samples,n,m):
    check(len(samples)==4 and all(len(batch)==4 for batch in samples),"missing samples")
    peak=0
    for repeat,(i,batch) in enumerate(zip(ORDER,samples)):
        for step,row in enumerate(batch):
            commands,gpu,missing=row["profile"]
            check(commands==2-i and gpu>0 and row["wall"]>0 and not missing,"invalid profile")
            ref=samples[0][step]["scores"]
            check(len(ref)==n+m,"missing scores")
            for a,b in zip(ref,row["scores"],strict=True):
                check(a[0]==b[0] and len(a)==len(b)==1+len(WATCH),"winner changed")
                for x,y in zip(a[1:],b[1:]):
                    check(math.isfinite(x-y) and abs(x-y)<.05,"score mismatch")
                    peak=max(peak,abs(x-y))
    for arm in (0,1):
        selected=[row for i,batch in zip(ORDER,samples) if i==arm for row in batch]
        print(n,m,arm,"median wall and GPU ms",round(median(r["wall"] for r in selected)/1e6,3),
              round(median(r["profile"][1] for r in selected)/1e6,3),"peak delta",peak,flush=True)


if __name__=="__main__":
    out,*paths=map(Path,sys.argv[2:])
    binding=[p.digest(path) for path in (p.MODEL,__file__,*paths)]
    check(len(paths)==2 and binding[-2]!=binding[-1],"need two builds")
    if sys.argv[1]=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(binding))
        run(paths,out)
    check(sys.argv[1] in ("run","audit") and json.loads((out/"plan.json").read_text())==binding,"inputs changed")
    for n,m in SHAPES:
        audit(json.loads((out/f"{n}-{m}.json").read_text()),n,m)
