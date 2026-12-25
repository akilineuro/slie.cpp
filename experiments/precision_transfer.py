"""Compare three isolated updates on source and fresh prompts at three KV precisions."""
import json
import os
from pathlib import Path
import sys

import precision_fit as fit
from precision_bank import check, r, plan, LIMIT, PREFIX
from audit_precision_bank import specification
from slie_cpp.slice_checks import verify
from experiments.token_traces import vocabulary

ROOT = Path("runs/precision-fit-01")
WIDTH = 8


def setup():
    spec = fit.run(ROOT,False)
    source = plan()
    tasks = source["tasks"]+spec["tests"]
    prefix = source["prefix"]
    head,*rows = r.encode([prefix]+[prefix+t[-1] for t in tasks])
    check(len(head)==PREFIX and len(rows)==80 and all(
        row[:PREFIX]==head and PREFIX<len(row)<=PREFIX+96 for row in rows),"prompt")
    paths = dict(parent=fit.PARENT,**{k:ROOT/f"{k}.slie" for k in spec["recipes"]})
    files = [__file__,ROOT/"plan.json",*paths.values(),os.environ["SLIE_LIBRARY"]]
    return dict(tasks=tasks,prefix=prefix,lengths=list(map(len,rows)),formats=source["formats"],
                inputs={str(p):r.t.digest(p) for p in files}),paths


def collect(e,slot,spec):
    rows = [[] for _ in spec["tasks"]]
    for start in range(0,len(rows),WIDTH):
        pending = {e._submit(slot,spec["prefix"]+task[-1],LIMIT):i for i,task in
                   enumerate(spec["tasks"][start:start+WIDTH],start)}
        for _ in range(256):
            if not pending:
                break
            for x in e.tick():
                row = rows[pending[x.id]]
                check(x.generated==len(row)+1,"generation order")
                row.append([x.token,x.piece.hex(),x.finish,x.cached_tokens,x.prompt_tokens])
                if x.finish or b"\n" in x.piece:
                    if not x.finish:
                        check(e.cancel(x.id),"cancel")
                    del pending[x.id]
        s = e.stats()
        check(not pending and not s["active"] and not s["queued"] and
              s["reserved"]==s["resident"]==PREFIX,"drain")
    return rows


def generate(out,spec,paths):
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=PREFIX+128*WIDTH,concurrency=WIDTH,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            for name,path in paths.items():
                raw = path.read_bytes()
                slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
                try:
                    rows = collect(e,slot,spec)
                    (out/f"{fmt}-{name}.json").write_text(json.dumps(rows))
                    print(fmt,name,flush=True,file=sys.stderr)
                finally:
                    check(e._retire(slot),"retire")


def line(row,pieces,size):
    check(1<=len(row)<=LIMIT,"trace length")
    result = bytearray()
    for i,(token,raw,finish,cached,length) in enumerate(row,1):
        stop,piece = pieces[token]
        reason = "stop" if stop else "length" if i==LIMIT else None
        check(cached==PREFIX and size==length and reason==finish and
              raw==("" if stop else piece.hex()),"metadata")
        result.extend(bytes.fromhex(raw))
        check(bool(reason or b"\n" in result)==(i==len(row)),"boundary")
    body,sep,_ = bytes(result).partition(b"\n")
    return body+sep


def changes(parent,child):
    pairs = list(zip(parent,child,strict=True))
    return dict(before=parent.count("pass"),after=child.count("pass"),
                gains=[i for i,(a,b) in enumerate(pairs) if a!="pass" and b=="pass"],
                losses=[i for i,(a,b) in enumerate(pairs) if a=="pass" and b!="pass"],
                unsupported=child.count("unsupported"))


def audit(out,spec,paths):
    check(spec==r.read(out/"plan.json"),"transfer inputs")
    checks = [specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        banks = {name:r.read(out/f"{fmt}-{name}.json") for name in paths}
        pieces = vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for bank in banks.values() for row in bank for x in row})
        statuses = {}
        for name,bank in banks.items():
            grades = []
            for row,size,task,oracles in zip(bank,spec["lengths"],spec["tasks"],checks,strict=True):
                answer = line(row,pieces,size)
                a,b = [verify(*task[2:4],answer,fn,limit=64) for fn in oracles]
                check(a==b,"disagreement")
                grades.append(a.status)
            statuses[name] = grades
        for panel,indices in [("source",slice(48)),("held",slice(48,None))]:
            for name,grades in statuses.items():
                if name!="parent":
                    yield dict(format=fmt,panel=panel,arm=name,
                               **changes(statuses["parent"][indices],grades[indices]))


if __name__=="__main__":
    check(sys.argv[1] in ("run","audit"),"mode")
    out = Path(sys.argv[2])
    spec,paths = setup()
    if sys.argv[1]=="run":
        generate(out,spec,paths)
    for row in audit(out,spec,paths):
        print(json.dumps(row))
