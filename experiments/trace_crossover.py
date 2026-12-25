"""Replay real traces at controlled change fractions. Time grading alone."""
from time import perf_counter_ns
from statistics import median
import sys
from trace_wide import ROOT, expected, source, save, r, check, PairedPanel, evaluate

DEST = ROOT/"mix"


def groups(parent,child):
    changed = [i for i,(a,b) in enumerate(zip(parent,child,strict=True)) if a!=b]
    same = [i for i,(a,b) in enumerate(zip(parent,child,strict=True)) if a==b]
    check(len(changed)>=32 and len(same)>=32,"need four independent batches per rate")
    for j in range(4):
        for count in (range(9) if j%2==0 else reversed(range(9))):
            start = j*8
            ids = sorted(changed[start:start+count]+same[start+count:start+8])
            yield j,count,ids


def benchmark(run):
    spec,banks,inputs = source()
    reference = r.read(ROOT/"reference.json")
    check(inputs==reference["inputs"],"reference inputs")
    paths = [__file__,ROOT/"reference.json","experiments/trace_wide.py",
             "experiments/paired_trace_grade.py","experiments/verified_trace.py"]
    manifest = {str(p):r.t.digest(p) for p in paths}
    panel = PairedPanel(spec,banks["parent"])
    answers = expected(reference,"full")
    check(panel.parent==expected(reference,"parent"),"parent")
    if run:
        DEST.mkdir(mode=0o700)
        save(DEST/"plan.json",manifest)
    check(r.read(DEST/"plan.json")==manifest,"benchmark inputs")
    times = [[] for _ in range(9)]
    for j,n,ids in groups(banks["parent"],banks["full"]):
        path = DEST/f"{j}-{n}.json"
        order = ["direct","reuse"] if (j+n)%2==0 else ["reuse","direct"]
        if run:
            rows = [banks["full"][i] for i in ids]
            durations = {}
            for arm in order:
                start = perf_counter_ns()
                values,hits = (panel.verify(ids,rows) if arm=="reuse" else (evaluate(spec,ids,rows),0))
                durations[arm] = perf_counter_ns()-start
                check(values==tuple(answers[i] for i in ids),"mixed verdict")
                check(hits==(8-n if arm=="reuse" else 0),"mixed hits")
            save(path,dict(ids=ids,ns=durations))
        record = r.read(path)
        ns = record["ns"]
        check(record["ids"]==ids and list(ns)==order and
              all(type(t) is int and t>0 for t in ns.values()),"measurement")
        times[n].append((ns["direct"],ns["reuse"]))
    report = []
    for n,pairs in enumerate(times):
        d,v = zip(*pairs)
        report.append(dict(changed=n,direct_ms=median(d)/1e6,reuse_ms=median(v)/1e6,
                           saved_ms=median(a-b for a,b in pairs)/1e6,wins=sum(a>b for a,b in pairs)))
        print(report[-1])
    if run:
        save(DEST/"report.json",report)
    check(report==r.read(DEST/"report.json"),"report")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    benchmark(sys.argv[1]=="run")
