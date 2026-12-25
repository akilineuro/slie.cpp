"""Measure an INT4 retry alongside live requests pinned to the source version."""
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock
import json
import os
import sys

from page_retry import PARENT, ROOT, SOURCE, check, r, retained, retries, stage

LONG = Path("runs/long-retry-metal-01/plan.json")
PUBLIC = 1024
MODES = ("direct","page","token")
LIMIT = 16


def plan():
    long = r.read(LONG)
    bank = r.read(SOURCE/"plan.json")
    paths = [PARENT,ROOT/"digit.slie"]
    for path in paths:
        check(r.t.digest(path)==bank["inputs"][str(path)],"adapter drift")
    prefix = long["public"]
    others = [prefix+t[-1] for t in bank["tasks"][176:179]]
    head,*rows = r.encode([prefix]+others)
    check(len(head)==PUBLIC and all(x[:PUBLIC]==head and PUBLIC<len(x)<=PUBLIC+96 for x in rows),"prefix")
    prompts = [others[0],*long["prompts"][:3]]
    sizes = [len(rows[0])-PUBLIC,*long["sizes"][:3]]
    files = [__file__,Path(__file__).with_name("page_retry.py"),LONG,SOURCE/"plan.json",
             *paths,r.MODEL,r.c.__file__,retries.__file__,os.environ["SLIE_LIBRARY"]]
    return dict(public=prefix,others=others[1:],lengths=list(map(len,rows[1:])),
                prompts=prompts,sizes=sizes,inputs={str(p):r.t.digest(p) for p in files}),paths


def collect(e,keys,rows,start):
    events = e.tick()
    now = clock()-start
    for x in events:
        row = rows[keys.index(x.id)]
        check(x.generated==len(row)+1 and (not row or not row[-1][2]),"output order")
        row.append([x.token,x.piece.hex(),x.finish,x.cached_tokens,x.prompt_tokens,now])


def measure(e,a,b,spec,i,mode):
    prompt = spec["prompts"][i]
    keys = [e._submit(a,prompt,LIMIT)]
    rows = [[]]
    origin = clock()
    for _ in range(1024):
        collect(e,keys,rows,origin)
        if rows[0]:
            break
    check(len(rows[0])==1,"missing initial token")
    for other in spec["others"]:
        keys.append(e._submit(a,other,LIMIT))
        rows.append([])
    for _ in range(64):
        collect(e,keys,rows,origin)
        if all(rows):
            break
    check(all(row and not row[-1][2] for row in rows),"no live siblings")
    first = rows[0]
    rows[0] = []
    counts = [0]+list(map(len,rows[1:]))
    before = e.stats()
    start = clock()
    if mode=="direct":
        check(e.cancel(keys[0]),"cancel")
        keys[0] = e._submit(b,prompt,LIMIT)
    elif mode=="page":
        check(retries.retry_metal_page(e,keys[0],b),"page rewind")
    else:
        check(mode=="token" and e._retry_prompt(keys[0],b),"token rewind")
    for _ in range(1024):
        collect(e,keys,rows,origin)
        if all(row and row[-1][2] for row in rows):
            break
    after = e.stats()
    check(not after["active"] and after["reserved"]==after["resident"]==PUBLIC,"drain")
    return dict(mode=mode,size=spec["sizes"][i],first=first,rows=rows,counts=counts,
                start=start-origin,work=after["processed"]-before["processed"])


def metrics(x,lengths):
    n = PUBLIC+x["size"]
    cache = dict(direct=PUBLIC,page=retained(n,PUBLIC),token=n-1)[x["mode"]]
    start = x["start"]
    rows = x["rows"]
    counts = x["counts"]
    check(len(rows)==len(counts)==3 and counts[0]==0 and min(counts[1:])>0,"counts")
    for row,size,keep,count in zip([x["first"],*rows],[n,n,*lengths],[PUBLIC,cache,PUBLIC,PUBLIC],
                                  [len(x["first"]),*counts],strict=True):
        check(0<len(row)<=LIMIT and all(event[3:5]==[keep,size] for event in row),"cache")
        check(all(a[-1]<b[-1] for a,b in zip(row,row[1:])),"clock")
        check(all((event[-1]<start)==(j<count) for j,event in enumerate(row)),"switch")
        check(all(not event[2] for event in row[:-1]),"early finish")
        if row is x["first"]:
            check(not row[-1][2],"initial stopped")
        else:
            check(count<len(row) and (row[-1][2]=="stop" or
                  (row[-1][2]=="length" and len(row)==LIMIT)),"unfinished")
    check(x["work"]==n-cache-1+sum(map(len,rows))-sum(counts),"work")
    gap = max(row[j][-1]-row[j-1][-1] for row,count in zip(rows[1:],counts[1:])
              for j in range(count,len(row)))
    return [(rows[0][0][-1]-start)/1e6,(rows[0][-1][-1]-start)/1e6,gap/1e6,x["work"]]


def orders():
    for j in range(3):
        order = MODES[j:]+MODES[:j]
        yield order
        yield order[::-1]


def run(out,spec,paths):
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    with r.c.Engine(r.MODEL,backend="metal",kv_format="int4",slots=4096,concurrency=3,
                    public_prefix=spec["public"]) as e:
        check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
        a,b = [stage(e,p) for p in paths]
        for mode in MODES:
            metrics(measure(e,a,b,spec,0,mode),spec["lengths"])
        for i,size in enumerate(spec["sizes"]):
            for j,order in enumerate(orders()):
                batch = [measure(e,a,b,spec,i,m) for m in order]
                for x in batch:
                    metrics(x,spec["lengths"])
                (out/f"{i}-{j}.json").write_text(json.dumps(batch,allow_nan=False))
                print(size,j,flush=True,file=sys.stderr)
        check(e._retire(b) and e._retire(a),"retire")


if __name__=="__main__":
    check(len(sys.argv)==3 and sys.argv[1]=="run","usage: page_load.py run OUTPUT")
    spec,paths = plan()
    run(Path(sys.argv[2]),spec,paths)
