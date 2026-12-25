"""Live parent-to-child retries with and without private KV reuse."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

from varied_fit import previous, fresh, transfer
from precision_bank import r, check, PREFIX, LIMIT
from slie_cpp import retries

ROOT = Path("runs/varied-fit-01")
SOURCE = Path("runs/varied-transfer-01")


def first(raw):
    body,sep,_ = raw.partition(b"\n")
    return body+sep


def trial(out):
    spec = r.read(SOURCE/"plan.json")
    tasks = list(fresh())
    check(spec["tasks"][112:]==tasks==r.read(ROOT/"plan.json")["tests"],"test prompts")
    paths = [previous.prior.old.PARENT,ROOT/"varied.slie"]
    for path in paths:
        check(spec["inputs"][str(path)]==r.t.digest(path),"adapter drift")
    prompts = [spec["prefix"]+t[-1] for t in tasks]
    rules = [transfer.specification(t)[1:] for t in tasks]
    def status(i,line):
        a,b = [transfer.verify(*tasks[i][2:4],line,f,limit=64) for f in rules[i]]
        check(a==b,"verifier disagreement")
        return a.status
    def verify(i,line):
        return {"wrong":"fail","pass":"pass","unsupported":"unknown"}[status(i,line)]

    out.mkdir(mode=0o700,exist_ok=False)
    files = [*paths,__file__,r.MODEL,retries.__file__,os.environ["SLIE_LIBRARY"],SOURCE/"plan.json"]
    (out/"plan.json").write_text(json.dumps({str(p):r.t.digest(p) for p in files}))
    for fmt in ("int4","fp32","int8"):
        banks = []
        with r.c.Engine(r.MODEL,backend="metal",slots=PREFIX+128*8,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            def stage(path):
                raw = path.read_bytes()
                return e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
            parent,child = map(stage,paths)
            try:
                for reuse in (False,True):
                    before = e.stats()
                    stream = retries.first_lines(e,prompts,width=8,refill=8,max_tokens=LIMIT,
                          initial_version=parent,reuse_prompt=reuse,verify=verify,
                          alternative=lambda i:(child,prompts[i]))
                    results = sorted(stream,key=lambda x:x.index)
                    after = e.stats()
                    check(after["resident"]==after["reserved"]==PREFIX and not after["active"]
                          and not after["queued"],"drain")
                    rows = []
                    for i,result in zip(range(len(tasks)),results,strict=True):
                        base,second = result.initial,result.retry
                        verdict = status(i,first(base.raw))
                        check(i==result.index and base.cached_tokens==PREFIX and
                              base.prompt_tokens==spec["lengths"][112+i] and
                              (second is not None)==(verdict=="wrong"),"retry policy")
                        if second:
                            check(second.prompt_tokens==base.prompt_tokens and
                                  second.cached_tokens in (PREFIX,base.prompt_tokens-1) and
                                  (reuse or second.cached_tokens==PREFIX),"cache count")
                        accepted = bool(second and status(i,first(second.raw))=="pass")
                        check(result.accepted==accepted and
                              result.line==first(second.raw if accepted else base.raw),"selection")
                        rows.append(dict(index=i,initial=base.tokens,retry=second.tokens if second else (),
                            status=verdict,accepted=accepted,cached=second.cached_tokens if second else 0))
                    banks.append(dict(rows=rows,processed=after["processed"]-before["processed"]))
            finally:
                check(e._retire(child) and e._retire(parent),"retire")
        (out/f"{fmt}.json").write_text(json.dumps(banks))
        rows = banks[1]["rows"]
        diff = [a["index"] for a,b in zip(banks[0]["rows"],rows,strict=True)
                if any(a[k]!=b[k] for k in ("initial","retry","accepted"))]
        saved = sum(x["cached"]-PREFIX for x in rows if x["cached"])
        if not diff:
            check(banks[0]["processed"]-banks[1]["processed"]==saved,"position mismatch")
        print(fmt,Counter(x["status"] for x in rows),sum(x["accepted"] for x in rows),
              sum(x["cached"]>PREFIX for x in rows),[b["processed"] for b in banks],diff,flush=True)


if __name__=="__main__":
    trial(Path(sys.argv[1]))
