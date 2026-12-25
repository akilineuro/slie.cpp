"""Same-request KV reuse across page boundaries, formats and backends."""
from pathlib import Path
from time import perf_counter_ns as clock
import os
import sys
import json

from stride_reuse import r,ARMS,mixed,check

PREFIX = 1024
FORMATS = ("fp32","bf16","int8","int4")
WATCH = [0,11,13,17,25,58,60,198,220,262,314,320,471,508,6732,2890,
         1536,9707,151643,151644,151645,1,7,8,16,18,19,20,21,22,23,24]


def make_inputs(backend):
    sizes = [513,1024,2047]+([8193] if backend=="metal" else [])
    public = "".join(f"# Shared field {i} uses a decimal index.\n" for i in range(88))
    suffixes = [list(mixed.tasks())[i][-1] for i in (32,54,65,87)[:len(sizes)]]
    def padded(stem,end,n):
        needed = n-len(r.encode([stem+end])[0])
        check(0<needed<256,"padding out of bounds")
        return stem+" item"*needed+end
    public = padded(public+"# Catalog", "\n",PREFIX)
    prompts = []
    for j,(n,q) in enumerate(zip(sizes,suffixes,strict=True)):
        lines = [f"# Section {j} field {i} maps to {(i*37+11)%991}.\n" for i in range(n//5)]
        per = len(r.encode(["".join(lines[:n//15])])[0])/(n//15)
        count = int((n-140)/per)
        stem = "".join(lines[:count])+"# Values"
        prompts.append(public+padded(stem,"\n"+q,n))
    head,*rows = r.encode([public,*prompts])
    check(len(head)==PREFIX and all(row[:PREFIX]==head and len(row)==PREFIX+n
          for n,row in zip(sizes,rows,strict=True)),"unexpected prompt boundary")
    return public,prompts,sizes


def plan(backend):
    check(backend in ("cpu","metal") and os.environ["SLIE_THREADS"]=="4","configuration")
    public,prompts,sizes = make_inputs(backend)
    paths = [__file__,r.MODEL,ARMS[101],os.environ["SLIE_LIBRARY"],r.c.__file__,r.BUILD/"slie"]
    return dict(public=public,prompts=prompts,sizes=sizes,formats=list(FORMATS),watch=WATCH,
                backend=backend,slots=PREFIX+max(sizes)+127,inputs={str(p):r.t.digest(p) for p in paths})


def events(e,key,count):
    rows = []
    for _ in range(1024):
        for x in e.tick(watch=WATCH):
            check(x.id==key and x.generated==len(rows)+1,"unexpected output")
            rows.append([x.token,x.piece.hex(),x.finish,x.cached_tokens,x.prompt_tokens,x.logits])
            if x.finish or len(rows)==count:
                return rows
    raise RuntimeError("no progress")


def measure(e,slot,prompt):
    before = e.stats()
    key = e.submit(prompt,8)
    base = events(e,key,2)
    check(not base[-1][2],"base stopped early")
    middle = e.stats()
    start = clock()
    check(e._retry_prompt(key,slot),"retry declined")
    retry = events(e,key,8)
    reused = clock()-start
    after = e.stats()
    start = clock()
    direct = events(e,e._submit(slot,prompt,8),8)
    full = clock()-start
    final = e.stats()
    return dict(base=base,retry=retry,direct=direct,reuse_ns=reused,direct_ns=full,
                stats=[before,middle,after,final])


def run(backend,out):
    spec = plan(backend)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    path = ARMS[101]
    data = path.read_bytes()
    for fmt in FORMATS:
        with r.c.Engine(r.MODEL,backend=backend,slots=spec["slots"],concurrency=1,
                        public_prefix=spec["public"],kv_format=fmt,q8=backend=="cpu") as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library mismatch")
            slot = e._stage(path,data[-32:].hex(),data[88:120].hex(),final_down=True)
            try:
                measure(e,slot,spec["public"]+"def warm(a, b):\n    return")
                for size,prompt in zip(spec["sizes"],spec["prompts"],strict=True):
                    row = measure(e,slot,prompt)
                    (out/f"{fmt}-{size}.json").write_text(json.dumps(row,allow_nan=False))
                    print(backend,fmt,size,row["reuse_ns"]/1e6,row["direct_ns"]/1e6,flush=True)
            finally:
                check(e._retire(slot),"retire")


if __name__=="__main__":
    run(sys.argv[1],Path(sys.argv[2]))
