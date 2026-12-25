"""Local Metal comparison of checked edits with and without a private adapter retry."""
from pathlib import Path
import json
import os
import sys
from time import perf_counter_ns as clock

from bounds_load import SOURCE,PARENT,r,transfer,check,slice_bounds,slice_checks
from boundary_fit import probes
from page_retry import stage
from slie_cpp import verified_edits,retries

ORDER = ("edit","retry","retry","edit")
CHILD = Path("runs/boundary-fit-01/boundary.slie")
PREFIX = 2048


def tasks():
    template = list(probes())
    for name in ("subsample_buffer","select_records"):
        for count in ("size","offset","amount","width"):
            for step in (2,4,5,7):
                for t in template[:2]:
                    mode,_,left,_,text = t
                    text = text.replace("probe_items",name).replace("size",count)
                    text = text.replace("0, 3, 6, ...",f"0, {step}, {2*step}, ...")
                    check(name in text and f"0, {step}, {2*step}, ..." in text,"template drift")
                    yield [mode,step,left,count,text]


def plan():
    old = r.read(SOURCE)
    lib = os.environ["SLIE_LIBRARY"]
    files = [__file__,SOURCE,r.MODEL,lib,PARENT,CHILD,transfer.__file__,r.c.__file__,
             retries.__file__,verified_edits.__file__,slice_bounds.__file__,slice_checks.__file__]
    inputs = {str(p):r.t.digest(p) for p in files}
    check(all(inputs[str(p)]==old["inputs"][str(p)] for p in (PARENT,CHILD,r.MODEL,lib,transfer.__file__)),"drift")
    panel = list(tasks())
    check(len({t[-1] for t in panel+old["tasks"]})==736,"overlap")
    prefix = old["prefix"]
    head, = r.encode([prefix])
    texts = [prefix+t[-1] for t in panel]
    ids = r.encode(texts[:32])+r.encode(texts[32:])
    check(len(ids)==64 and len(head)==PREFIX and all(x[:PREFIX]==head and
          PREFIX<len(x)<=PREFIX+96 for x in ids),"boundaries")
    return dict(tasks=panel,inputs=inputs,formats=old["formats"],lengths=list(map(len,ids)),
                order=list(ORDER),prefix=prefix,criterion="gain at least one complete pair per format without individual losses or initial token drift")


class Monitor:
    def __init__(self,e):
        self.engine = e
        self.high = dict(reserved=0,resident=0,active=0,queued=0)

    def __getattr__(self,name):
        return getattr(self.engine,name)

    def sample(self):
        s = self.engine.stats()
        for k in self.high:
            self.high[k] = max(self.high[k],s[k])
        check(s["reserved"]<=s["capacity"] and s["resident"]<=s["capacity"],"pool")

    def tick(self):
        self.sample()
        events = self.engine.tick()
        self.sample()
        return events


def trial(engine,slots,spec,rules,mode,count):
    e = Monitor(engine)
    prompts = [spec["prefix"]+t[-1] for t in spec["tasks"][:count]]
    def verify(i,line):
        ref,a,b,_ = rules[i]
        if line==ref:
            return "pass"
        x,y = [transfer.verify(*spec["tasks"][i][2:4],line,fn,limit=64) for fn in (a,b)]
        check(x==y,"oracle disagreement")
        return {"pass":"pass","wrong":"fail","unsupported":"unknown"}[x.status]
    def propose(i,line):
        return rules[i][-1](*spec["tasks"][i][2:4],line)
    def retry(i):
        return slots[1],prompts[i]
    before = e.stats()
    start = clock()
    stream = verified_edits.first_lines(e,prompts,width=8,refill=1,max_tokens=32,
                initial_version=slots[0],reuse_prompt=True,verify=verify,propose=propose,
                alternative=retry if mode=="retry" else None)
    batch = list(stream)
    elapsed = clock()-start
    s = e.stats()
    check(s["reserved"]==s["resident"]==PREFIX and not s["active"] and not s["queued"],"drain")
    rows = []
    for sel in sorted(batch,key=lambda x:x.generation.index):
        x = sel.generation
        check(x.index==len(rows),"ordering")
        rows.append(dict(ids=[a.tokens for a in x.attempts],line=sel.line.hex(),edited=sel.edit is not None,
                    accepted=x.accepted,cache=[a.cached_tokens for a in x.attempts],
                    lengths=[a.prompt_tokens for a in x.attempts],ns=x.ready_ns-x.initial.submitted_ns))
    check(len(rows)==count,"coverage")
    return dict(mode=mode,rows=rows,ns=elapsed,positions=s["processed"]-before["processed"],
                high=e.high,capacity=s["capacity"],bytes_per_token=s["bytes_per_token"])


def run(out):
    spec = plan()
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    rules,prepared = [],{}
    for task in spec["tasks"]:
        ref,a,b = transfer.specification(task)
        key = tuple(task[:2])
        if key not in prepared:
            prepared[key] = slice_bounds.prepare(a,b)
        rules.append((ref,a,b,prepared[key]))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            slots = [stage(e,p) for p in (PARENT,CHILD)]
            trial(e,slots,spec,rules,"retry",8)
            for j,mode in enumerate(ORDER):
                result = trial(e,slots,spec,rules,mode,64)
                (out/f"{fmt}-{j}.json").write_text(json.dumps(result))
                print(fmt,j,mode,result["positions"],result["high"],sum(x["accepted"] for x in result["rows"]),flush=True)
            check(all(e._retire(slot) for slot in slots[::-1]),"retire")


if __name__=="__main__":
    run(Path(sys.argv[1]))
