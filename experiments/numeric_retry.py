"""Recheck numeric failures live, accepting only independently verified child passes."""
from pathlib import Path
import json
import os
import sys

from numeric_transfer import ROOT, PARENT, PREFIX, r, transfer, check
from numeric_fit import held
from adapter_retry import first,retries

SOURCE = Path("runs/numeric-transfer-01")


def run(out):
    spec = r.read(SOURCE/"plan.json")
    tasks = list(held())
    check(spec["tasks"][176:]==tasks,"test bank")
    paths = (PARENT,ROOT/"digit.slie")
    for path in paths:
        check(r.t.digest(path)==spec["inputs"][str(path)],"adapter drift")
    prompts = [spec["prefix"]+task[-1] for task in tasks]
    validators = [transfer.specification(t)[1:] for t in tasks]

    def verify(i,line):
        a,b = [transfer.verify(*tasks[i][2:4],line,fn,limit=64) for fn in validators[i]]
        check(a==b,"verification disagreement")
        return {"pass":"pass","wrong":"fail","unsupported":"unknown"}[a.status]

    out.mkdir(mode=0o700,exist_ok=False)
    files = [__file__,r.MODEL,*paths,os.environ["SLIE_LIBRARY"],retries.__file__,SOURCE/"plan.json",
             *(SOURCE/f"{fmt}-{name}.json" for fmt in spec["formats"] for name in ("parent","digit"))]
    (out/"plan.json").write_text(json.dumps({str(p):r.t.digest(p) for p in files}))
    for fmt in spec["formats"]:
        ref,child = [r.read(SOURCE/f"{fmt}-{name}.json")[176:] for name in ("parent","digit")]
        with r.c.Engine(r.MODEL,backend="metal",slots=PREFIX+128*8,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            def stage(path):
                raw = path.read_bytes()
                return e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
            a,b = map(stage,paths)
            try:
                trials = []
                for reuse in (True,False):
                    before = e.stats()["processed"]
                    rows = []
                    for result in retries.first_lines(e,prompts,width=8,refill=8,max_tokens=32,
                            initial_version=a,reuse_prompt=reuse,verify=verify,alternative=lambda i:(b,prompts[i])):
                        i = result.index
                        attempt = result.initial
                        retry = result.retry
                        status = verify(i,first(attempt.raw))
                        check(
                              attempt.prompt_tokens==spec["lengths"][176+i] and attempt.cached_tokens==PREFIX and
                              (retry is not None)==(status=="fail"),"parent or decision mismatch")
                        if retry:
                            check(retry.cached_tokens==(attempt.prompt_tokens-1 if reuse and len(attempt.tokens)<32 else PREFIX) and
                                  retry.prompt_tokens==attempt.prompt_tokens,"retry mismatch")
                        check(result.accepted==bool(retry and verify(i,first(retry.raw))=="pass") and
                              result.line==first(retry.raw if result.accepted else attempt.raw),"selection")
                        rows.append(dict(index=i,status=status,accepted=result.accepted,
                                         initial=attempt.tokens,retry=retry.tokens if retry else (),
                                         parent_match=list(attempt.tokens)==[x[0] for x in ref[i]],
                                         child_match=not retry or list(retry.tokens)==[x[0] for x in child[i]],
                                         saved=retry.cached_tokens-PREFIX if retry else 0))
                    stats = e.stats()
                    check(sorted(x["index"] for x in rows)==list(range(64)) and
                          stats["reserved"]==stats["resident"]==PREFIX and not stats["active"]
                          and not stats["queued"],"drain")
                    rows.sort(key=lambda x:x["index"])
                    trials.append(dict(rows=rows,processed=stats["processed"]-before))
                    print(fmt,reuse,sum(x["status"]=="pass" for x in rows),sum(x["status"]=="fail" for x in rows),
                          sum(x["accepted"] for x in rows),sum(x["saved"] for x in rows),
                          [x["index"] for x in rows if not x["parent_match"]],
                          [x["index"] for x in rows if not x["child_match"]],flush=True)
                (out/f"{fmt}.json").write_text(json.dumps(trials))
                changes = [x["index"] for x,y in zip(trials[0]["rows"],trials[1]["rows"],strict=True)
                           if any(x[k]!=y[k] for k in ("initial","retry","accepted"))]
                print(fmt,"paired changes",changes,flush=True)
                if not changes:
                    check(trials[1]["processed"]-trials[0]["processed"]==
                          sum(x["saved"] for x in trials[0]["rows"]),"position mismatch")
            finally:
                check(e._retire(b) and e._retire(a),"retire")


if __name__=="__main__":
    run(Path(sys.argv[1]))
