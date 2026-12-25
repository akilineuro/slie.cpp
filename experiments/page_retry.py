"""Final-page retries under checked traffic and longer private prefixes."""
import json
import os
from pathlib import Path
import sys

from numeric_retry import PARENT, ROOT, SOURCE, PREFIX, check, r, held, transfer, retries
from long_retry import events, WATCH


def retained(length,cached):
    check(length>cached>=0,"private suffix")
    return max(cached,(length-1)//64*64)


def stage(engine,path):
    raw = path.read_bytes()
    return engine._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)


def trial(out):
    spec = r.read(SOURCE/"plan.json")
    paths = [PARENT,ROOT/"digit.slie"]
    for path in paths:
        check(r.t.digest(path)==spec["inputs"][str(path)],"adapter drift")
    tasks = list(held())
    check(tasks==spec["tasks"][176:],"tasks")
    prompts = [spec["prefix"]+task[-1] for task in tasks]
    validators = [transfer.specification(t)[1:] for t in tasks]
    def verify(i,line):
        a,b = [transfer.verify(*tasks[i][2:4],line,fn,limit=64) for fn in validators[i]]
        check(a==b,"oracles")
        return {"pass":"pass","wrong":"fail","unsupported":"unknown"}[a.status]

    long = Path("runs/long-retry-metal-01/plan.json")
    files = [__file__,r.MODEL,*paths,os.environ["SLIE_LIBRARY"],retries.__file__,SOURCE/"plan.json",long]
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps({str(p):r.t.digest(p) for p in files}))
    with r.c.Engine(r.MODEL,backend="metal",slots=PREFIX+128*8,concurrency=8,
                    public_prefix=spec["prefix"],kv_format="int4") as e:
        check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
        a,b = [stage(e,p) for p in paths]
        banks = {}
        for mode in ("direct","page","token"):
            before = e.stats()
            rows = []
            stream = retries.first_lines(e,prompts,width=8,refill=8,max_tokens=32,
                        initial_version=a,reuse_prompt=mode!="direct",replay_final_page=mode=="page",
                        verify=verify,alternative=lambda i:(b,prompts[i]))
            for result in sorted(stream,key=lambda x:x.index):
                i = result.index
                initial,retry = result.initial,result.retry
                n = spec["lengths"][176+i]
                check(i==len(rows) and initial.cached_tokens==PREFIX and initial.prompt_tokens==n,"initial")
                if retry:
                    expected = dict(direct=PREFIX,page=retained(n,PREFIX),token=n-1)[mode]
                    check(retry.cached_tokens==expected and retry.prompt_tokens==n,"cache accounting")
                rows.append([initial.tokens,retry.tokens if retry else (),result.accepted])
            s = e.stats()
            check(len(rows)==64 and not s["active"] and s["reserved"]==s["resident"]==PREFIX,"drain")
            banks[mode]=rows
            print(mode,s["processed"]-before["processed"],sum(bool(x[1]) for x in rows),sum(x[2] for x in rows),
                  [i for i,row in enumerate(rows) if row!=banks["direct"][i]],flush=True)
        (out/"checked.json").write_text(json.dumps(banks))
        check(e._retire(b) and e._retire(a),"retire")
    spec = r.read(long)
    with r.c.Engine(r.MODEL,backend="metal",slots=spec["slots"],concurrency=1,
                    public_prefix=spec["public"],kv_format="int4") as e:
        a,b = [stage(e,p) for p in paths]
        for size,prompt in zip(spec["sizes"],spec["prompts"],strict=True):
            key = e._submit(a,prompt,8)
            original = events(e,key,2)
            check(len(original)==2 and not original[-1][2],"base")
            s = e.stats()
            check(retries.retry_metal_page(e,key,b),"rewind")
            page = events(e,key,8)
            after = e.stats()
            direct = events(e,e._submit(b,prompt,8),8)
            final = e.stats()
            n = 1024+size
            keep = retained(n,1024)
            check(all(x[3:5]==[keep,n] for x in page) and all(x[3:5]==[1024,n] for x in direct),"cache")
            work = after["processed"]-s["processed"]
            full = final["processed"]-after["processed"]
            check(work==n-keep+len(page)-1 and full==size+len(direct)-1 and
                  final["reserved"]==final["resident"]==1024,"accounting")
            (out/f"{size}.json").write_text(json.dumps([page,direct],allow_nan=False))
            print(n,work,full,[x[:3]+x[4:] for x in page]==[x[:3]+x[4:] for x in direct],flush=True)
        check(e._retire(b) and e._retire(a),"retire")


if __name__=="__main__":
    trial(Path(sys.argv[1]))
