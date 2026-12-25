"""Full-panel comparison with all output statuses and raw decoded lines retained."""
from time import perf_counter
import sys
from trace_reference import ROOT, FULL, source, save, check, r
from priority_time import transfer, subset
from paired_trace_grade import PairedPanel, Verdict, evaluate
from priority_audit import summarize

ARMS = ("reuse","direct","direct","reuse")


def expected(reference,name):
    return tuple(Verdict(mark,i in reference["extra"][name],bytes.fromhex(line))
                 for i,(mark,line) in enumerate(zip(reference["marks"][name],
                                                    reference["lines"][name],strict=True)))


def execute(spec,panel,arm):
    batches = []
    start = perf_counter()
    with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                    public_prefix=spec["prefix"],kv_format="int4") as engine:
        raw = FULL.read_bytes()
        slot = engine._stage(FULL,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
        try:
            for i in range(0,len(panel.parent),8):
                ids = list(range(i,min(i+8,len(panel.parent))))
                sample = subset(spec,ids)
                before = engine.stats()["processed"]
                rows = transfer.collect(engine,slot,sample)
                check(engine.stats()["processed"]-before==sum(n-2048+len(row)-1
                      for n,row in zip(sample["lengths"],rows,strict=True)),"cost")
                generated = perf_counter()-start
                grades,reused = (panel.verify(ids,rows) if arm=="reuse" else
                                 (evaluate(spec,ids,rows),0))
                finished = perf_counter()-start
                batches.append(dict(ids=ids,bank=rows,marks=[v.primary for v in grades],
                                    extra=[v.supplemental for v in grades],lines=[v.line.hex() for v in grades],
                                    generated=generated,finished=finished,reused=reused))
        finally:
            check(engine._retire(slot),"retire")
    return dict(total=perf_counter()-start,batches=batches)


def trial(run):
    spec,banks,inputs = source()
    reference = r.read(ROOT/"reference.json")
    check(inputs==reference["inputs"],"reference inputs")
    paths = [__file__,"experiments/paired_trace_grade.py","experiments/verified_trace.py",
             "experiments/priority_audit.py",ROOT/"reference.json"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in paths},arms=list(ARMS))
    if run:
        save(ROOT/"plan.json",plan)
    check(plan==r.read(ROOT/"plan.json"),"timing inputs")
    panel = PairedPanel(spec,banks["parent"])
    check(panel.parent==expected(reference,"parent"),"parent mismatch")
    candidate = expected(reference,"full")
    ids = list(range(len(candidate)))
    report = []
    for j,arm in enumerate(ARMS):
        path = ROOT/f"arm-{j}.json"
        if run:
            save(path,execute(spec,panel,arm))
        saved = r.read(path)
        batches = saved["batches"]
        _,rows,marks = summarize(ids,ids,8,batches,0,saved["total"])
        check([rows[i] for i in ids]==banks["full"],"generation mismatch")
        for b in batches:
            wanted = tuple(candidate[i] for i in b["ids"])
            check(b["marks"]==[v.primary for v in wanted] and
                  b["extra"]==[v.supplemental for v in wanted] and
                  b["lines"]==[v.line.hex() for v in wanted],"verdict mismatch")
            hits = sum(banks["parent"][i]==rows[i] for i in b["ids"])
            check(b["reused"]==(hits if arm=="reuse" else 0),"hit count")
        def passed(i):
            return panel.parent[i].primary=="pass"
        result = dict(arm=arm,total=saved["total"],reused=sum(b["reused"] for b in batches),
                      grading=sum(b["finished"]-b["generated"] for b in batches),
                      losses=[i for i in ids if passed(i) and marks[i]!="pass"],
                      gains=[i for i in ids if not passed(i) and marks[i]=="pass"])
        print(result,flush=True)
        report.append(dict(result,digest=r.t.digest(path)))
    if run:
        save(ROOT/"report.json",report)
    check(report==r.read(ROOT/"report.json"),"audit")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    trial(sys.argv[1]=="run")
