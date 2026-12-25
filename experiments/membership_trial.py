"""Offline method choice on synthetic membership filters. Never runs generated code."""
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys
import time
import tracemalloc

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_qualification as q
from experiments.token_traces import audit_answers

# Two prewritten implementations. Never pass caller content into these fixtures.
def scan(keys,queries):
    return [x for x in queries if x in keys]


def indexed(keys,queries):
    table=set(keys)
    return [x for x in queries if x in table]


def reference(keys,queries):
    return [x for x in queries if any(k==x for k in keys)]


def verify():
    values=[seq for n in range(4) for seq in itertools.product((-1,0,1),repeat=n)]
    for left,right in itertools.product(values,repeat=2):
        keys,queries=list(left),list(right)
        expected=reference(keys,queries)
        for fn in (scan,indexed):
            if fn(keys,queries)!=expected or tuple(keys)!=left or tuple(queries)!=right:
                raise ValueError("wrong membership behavior")
    keys,queries=[[1],[2],[2]],[[2],[3],[2],[1]]
    if scan(keys,queries)!=reference(keys,queries):
        raise ValueError("nested list failure")
    try:
        indexed(keys,queries)
    except TypeError:
        return len(values)**2
    raise ValueError("expected unhashable keys")


def measure():
    keys=list(range(1024))
    results={}
    for kind,queries,reps in (("many",list(range(512,1536)),3),("one",[0],1000)):
        expected=reference(keys,queries)
        timings={fn.__name__:[] for fn in (scan,indexed)}
        peaks={}
        for fn in (scan,indexed):
            if fn(keys,queries)!=expected:
                raise ValueError("fixture mismatch")
            tracemalloc.start()
            try:
                fn(keys,queries)
                peaks[fn.__name__]=tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        for i in range(8):
            for fn in ((scan,indexed) if i%2==0 else (indexed,scan)):
                start=time.perf_counter_ns()
                for _ in range(reps):
                    fn(keys,queries)
                timings[fn.__name__].append((time.perf_counter_ns()-start)/reps)
        results[kind]=dict(ns=timings,peak_bytes=peaks,
                           median_ns={k:statistics.median(v) for k,v in timings.items()})
        winner,other=("indexed","scan") if kind=="many" else ("scan","indexed")
        if not all(2*x<y for x,y in zip(timings[winner],timings[other],strict=True)):
            raise ValueError("insufficient timing separation for the proposed labels")
    return results


NAMES=(("select_catalog","codes","orders"),("choose_lookup","items","checks"),
       ("prepare_index","keys","probes"),("make_filter","allowed","requests"))
CASES={
    "many":"Check 1024 integers, half absent, against a list of 1024 distinct integers.",
    "one":"Check just one integer, the first item in a list of 1024 integers.",
    "nested":"Check lists of integers against a list of lists of integers, using equality.",
}
LESSON=("For many lookups on integers, build a set once. For one early hit, keep the list. "
        "Lists cannot be set members. ")


CONTEXT={"direct":"","lesson":LESSON,
         "neutral":("The lookup can be a list or a set. This function prepares the lookup. "
                    "The caller will use it for membership checks. ")}


def render(t,mode):
    return q.prompt((*t[:4],CONTEXT[mode]+t[4]))


def panel():
    for kind,desc in CASES.items():
        for name,a,b in NAMES:
            text=(f"{desc} Choose the faster valid Python lookup for use in [x for x in {b} if x in lookup]. "
                  f"Include construction cost. Return only {a} or set({a}).")
            yield kind,(None,name,a,b,text)


def choice(task,row):
    # A complete line must match exactly one reviewed spelling.
    line,newline,_=bytes.fromhex(row["raw"]).partition(b"\n")
    name=task[2].encode()
    if newline:
        return {name:"scan",b"set("+name+b")":"indexed"}.get(line.strip(),"unknown")
    return "unknown"


def run(build,model,out):
    out.mkdir(mode=0o700,exist_ok=False)
    tasks=[t for _,t in panel()]
    expected={q.prompt(t):"indexed" if kind=="many" else "scan" for kind,t in panel()}
    if len(expected)!=12:
        raise ValueError("duplicate task")
    checks=verify()
    timing=measure()
    print("input pairs",checks,"timing",[(k,d["median_ns"],d["peak_bytes"]) for k,d in timing.items()],flush=True)
    def digest(path):
        with open(path,"rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()
    records={}
    with q.Engine(model,backend="metal",slots=2048,concurrency=4,q8=False) as engine:
        spec=dict(expected=expected,contexts=CONTEXT,fixture_pairs=checks,cost=timing,
                  inputs={m:[render(t,m) for t in tasks] for m in CONTEXT},
                  model=digest(model),library=digest(engine._lib._name),driver=digest(__file__),
                  trace=digest(q.__file__),cli=digest(build/"slie"),
                  python=sys.version,release=False)
        (out/"plan.json").write_text(json.dumps(spec,indent=2))
        for width in (4,1):
            for mode in (list(CONTEXT) if width==4 else list(reversed(CONTEXT))):
                rows=q.trace(engine,0,tasks if width==4 else tasks[::-1],width,
                             render=lambda t,m=mode:render(t,m))
                records[mode,width]=rows
                (out/f"{mode}-{width}.json").write_text(json.dumps(rows))
    print("traces",audit_answers(build/"slie",model,records.values()))
    counts={}
    for kind,t in panel():
        p=q.prompt(t)
        flags=[]
        for mode in CONTEXT:
            a,b=(records[mode,w][p] for w in (4,1))
            if any(a[k]!=b[k] for k in ("raw","generated")):
                raise ValueError("serial replay mismatch")
            prediction=choice(t,a)
            flags.append(prediction==expected[p])
            key=kind,mode,prediction
            counts[key]=counts.get(key,0)+1
        key=tuple(flags)
        counts[key]=counts.get(key,0)+1
    print(counts)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
