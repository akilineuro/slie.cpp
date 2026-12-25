"""Paired, reversed-order timing of selective second retries in a rolling window."""
from pathlib import Path
from time import perf_counter_ns as clock
import json
import os
import sys

from contrast_retry import SOURCE,ROOT,fit,r,transfer,retries,adapter_slots,stage,check,PREFIX

ORDER = ("full","selective","selective","full")


def tasks():
    for name in ("collect_offsets","stride_view","take_positions","extract_group"):
        for left,right in (("stream","limit"),("points","qty")):
            for step in (2,3,6,9):
                for mode,verb in (("head","Keep"),("drop","Remove")):
                    yield [mode,step,left,right,
                        f"def {name}({left}, {right}):\n    # {verb} the first {right} values of {left}. "
                        f"From the resulting list take positions 0, {step}, {step*2}, ... using Python slicing.\n"
                        f"    # Assume 0 <= {right} <= len({left}).\n    return"]


def proceed(initial,latest):
    return len(latest)<16 and latest!=initial


def plan():
    old = r.read(SOURCE/"plan.json")
    paths = dict(parent=fit.base.PARENT,contrast=ROOT/"contrast.slie",compact=fit.COMPACT/"compact.slie")
    for path in paths.values():
        check(r.t.digest(path)==old["inputs"][str(path)],"version drift")
    check(r.t.digest(r.MODEL)==r.read(ROOT/"plan.json")["inputs"][str(r.MODEL)],"checkpoint")
    panel = list(tasks())
    check(len({t[-1] for t in old["tasks"]+panel})==len(old["tasks"])+64,"overlap")
    prefix = old["prefix"]
    head, = r.encode([prefix])
    lengths = []
    for start in (0,32):
        for ids in r.encode([prefix+t[-1] for t in panel[start:start+32]]):
            check(ids[:PREFIX]==head and PREFIX<len(ids)<=PREFIX+64,"boundaries")
            lengths.append(len(ids))
    check(len(head)==PREFIX and len(lengths)==64,"coverage")
    files = [__file__,r.MODEL,*paths.values(),os.environ["SLIE_LIBRARY"],adapter_slots.__file__,
             retries.__file__,transfer.__file__,SOURCE/"plan.json"]
    return dict(tasks=panel,prefix=prefix,lengths=lengths,formats=old["formats"],order=list(ORDER),
                inputs={str(p):r.t.digest(p) for p in files},
                criterion="preserve every full-plan pass and reduce processed positions in each format"),paths


def trial(e,slots,spec,validators,mode,count):
    prompts = [spec["prefix"]+t[-1] for t in spec["tasks"][:count]]
    def verify(i,line):
        a,b = [transfer.verify(*spec["tasks"][i][2:4],line,fn,limit=64) for fn in validators[i]]
        check(a==b,"verification disagreement")
        return {"pass":"pass","wrong":"fail","unsupported":"unknown"}[a.status]
    def alternative(i):
        return retries.RetryPlan(tuple(retries.Retry(slots[k],prompts[i]) for k in ("contrast","compact")))
    def continuation(i,initial,latest,status):
        return proceed(initial.tokens,latest.tokens)
    before = e.stats()
    start = clock()
    stream = retries.first_lines(e,prompts,width=8,refill=8,max_tokens=32,initial_version=slots["parent"],
                reuse_prompt=True,replay_final_page=True,verify=verify,alternative=alternative,
                continue_retry=continuation if mode=="selective" else None)
    results = list(stream)
    elapsed = clock()-start
    after = e.stats()
    check(not after["active"] and not after["queued"] and
          after["reserved"]==after["resident"]==PREFIX,"drain")
    rows = []
    for i,x in enumerate(sorted(results,key=lambda x:x.index)):
        check(i==x.index and all(a.cached_tokens==PREFIX and a.prompt_tokens==spec["lengths"][i]
                               for a in x.attempts),"request accounting")
        rows.append(dict(ids=[a.tokens for a in x.attempts],accepted=x.accepted,line=x.line.hex(),
                         ns=x.ready_ns-x.initial.submitted_ns))
    check(len(rows)==count,"results")
    return dict(mode=mode,rows=rows,ns=elapsed,positions=after["processed"]-before["processed"])


def run(out):
    spec,paths = plan()
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    validators = [transfer.specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,public_prefix=spec["prefix"],
                        kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            adapter_slots.set_adapter_slots(e,3)
            slots = {name:stage(e,path) for name,path in paths.items()}
            trial(e,slots,spec,validators,"full",8)
            for i,mode in enumerate(ORDER):
                result = trial(e,slots,spec,validators,mode,64)
                (out/f"{fmt}-{i}.json").write_text(json.dumps(result))
                print(fmt,mode,result["positions"],round(result["ns"]/1e9,2),flush=True)
            check(all(e._retire(s) for s in slots.values()),"retire")


if __name__=="__main__":
    run(Path(sys.argv[1]))
