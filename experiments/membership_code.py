"""Isolated Qwen code completion trial with paired workloads and executable oracles."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_trial import scan,indexed,reference,q
from experiments.membership_labels import check,digest
from experiments.token_traces import audit_answers
from experiments.formula_fit import payload,verify

SPLITS=("fit","primary","confirmation")
# Each pair shares all details except demand. No test names appear in training.
BANK=(
    ("tickets","passes",320,"int"),("districts","areas",352,"int"),
    ("readings","samples",416,"int"),("locks","pins",480,"int"),
    ("packages","labels",544,"str"),("stations","stops",608,"str"),
    ("devices","tags",672,"str"),("receipts","names",736,"str"),
    ("squares","cells",800,"pair"),("edges","links",864,"pair"),
    ("markers","points",928,"pair"),("segments","ends",992,"pair"))
TYPES={"int":"integers","str":"strings","pair":"pairs of integers stored as tuples",
       "nested":"pairs of integers stored as lists"}
RETENTION=(("vectors","rows",17),("shapes","paths",23),("colors","pixels",29))
MODES=("direct","scan_first","set_first")


def fixtures():
    for s,split in enumerate(SPLITS):
        for name,keys,n,kind in BANK[4*s:4*s+4]:
            for demand in ("few","many"):
                yield split,name,keys,n,kind,demand
        yield split,*RETENTION[s],"nested","many"


def values(case):
    _,_,_,n,kind,demand=case
    def item(i):
        return {"int":i,"str":f"id_{i}","pair":(i,i+1),"nested":[i,i+1]}[kind]
    keys=[item(i) for i in range(n)]
    indices=[0,1] if demand=="few" else [n-1,n+1,0,n-1]*(n//4)
    return keys,[item(i) for i in indices]


def answer(case):
    return "indexed" if case[4]!="nested" and case[5]=="many" else "scan"


def evidence(case):
    keys,queries=values(case)
    expected=reference(keys,queries)
    check(scan(keys,queries)==expected,"scan mismatch")
    try:
        output=indexed(keys,queries)
    except TypeError:
        check(case[4]=="nested","unexpected type error")
        return "invalid set"
    check(case[4]!="nested" and output==expected,"set mismatch")
    times=[]
    reps=4 if case[5]=="many" else 500
    for i in range(6):
        pair={}
        for fn in ((scan,indexed) if i%2==0 else (indexed,scan)):
            start=time.perf_counter_ns()
            for _ in range(reps):
                fn(keys,queries)
            pair[fn.__name__]=(time.perf_counter_ns()-start)/reps
        other="scan" if answer(case)=="indexed" else "indexed"
        check(0<2*pair[answer(case)]<pair[other],"speed label not replicated")
        times.append(pair)
    return times


def task(case):
    split,name,keys,n,kind,demand=case
    volume=("only two checks for the first two items" if demand=="few" else
            f"{len(values(case)[1])} checks cycling through last, missing, first, last")
    desc=(f"{keys} is a list of {n} distinct {TYPES[kind]}. The caller makes {volume}. "
          f"Return {keys} or set({keys}) for membership tests. Minimize total time including setup.")
    return split,name,keys,"queries",desc


def demo(first):
    demos=['def lookup_badges(badges, queries):\n    """Two checks at the start of an integer list."""\n    return badges\n\n',
           'def lookup_tracks(tracks, queries):\n    """Thousands of checks, often absent, on an integer list."""\n    return set(tracks)\n\n']
    return "".join(demos if first=="scan_first" else reversed(demos))


def render(t,mode):
    return ("" if mode=="direct" else demo(mode))+q.prompt(t)


def target(case):
    name=case[2]
    return " "+(f"set({name})" if answer(case)=="indexed" else name)+"\n"


def classify(case,row):
    # Map only complete approved expressions to the two audited functions.
    # Never evaluate generated code or infer an answer from a truncated line.
    line,sep,_=bytes.fromhex(row["raw"]).partition(b"\n")
    name=case[2].encode()
    if not sep or not line.startswith(b" "):
        return "unknown"
    return {name:"scan",b"set("+name+b")":"indexed"}.get(line.strip(),"unknown")


def source_rows(base):
    train,guards={},{}
    for case in fixtures():
        if case[0]!="fit":
            continue
        p=q.prompt(task(case))
        row=base[p]
        observed=classify(case,row)
        if observed==answer(case):
            guards[p]=row["generated"]
        elif observed!="unknown":
            train[p]=target(case)
    return train,guards


def make_plan(build,model,library):
    cases=list(fixtures())
    inputs={m:[render(task(c),m) for c in cases] for m in MODES}
    check(len(set(sum(inputs.values(),[])))==len(cases)*len(MODES),"duplicate prompts")
    return dict(inputs=inputs,cases=cases,expected=[target(c) for c in cases],
                model=digest(model),library=digest(library),driver=digest(__file__),
                cli=digest(build/"slie"),trainer=digest(build/"slie-fit-down"),
                trace=digest(q.__file__),python=sys.version,release=False,
                gate="gain complete pairs on both held-out panels versus direct, lose no previous hits including retention")


def evaluate(engine,slot,build,model,out,name):
    tasks=[task(c) for c in fixtures()]
    records={}
    for width in (4,1):
        for m in (MODES if width==4 else MODES[::-1]):
            rows=q.trace(engine,slot,tasks if width==4 else tasks[::-1],width,
                         render=lambda t:render(t,m))
            (out/f"{name}-{m}-{width}.json").write_text(json.dumps(rows))
            records[m,width]=rows
    print(name,"traces",audit_answers(build/"slie",model,records.values()),flush=True)
    for m in MODES:
        for p,row in records[m,4].items():
            check(all(row[k]==records[m,1][p][k] for k in ("raw","generated")),"unstable answer")
    return records["direct",4]


def run(build,model,out):
    out.mkdir(mode=0o700,exist_ok=False)
    costs=[evidence(c) for c in fixtures()]
    with q.Engine(model,slots=2048,backend="metal",q8=False,concurrency=4) as engine:
        plan=make_plan(build,model,engine._lib._name)
        (out/"plan.json").write_text(json.dumps(dict(plan,costs=costs)))
        base=evaluate(engine,0,build,model,out,"base")
        train,guards=source_rows(base)
        print("corrections",len(train),"guards",len(guards),flush=True)
        check(train and guards,"insufficient verified examples")
        body,counts=payload(build/"slie",model,train,guards)
        path=out/"candidate.slie"
        start=time.monotonic()
        data=subprocess.check_output([build/"slie-fit-down",model,path,"--seed","42",
                "--share-prefix","--batch-suffixes","--no-loss-stop"],input=body,timeout=600)
        info=dict(line.split("\t") for line in data.decode().splitlines())
        verify(path,info,counts)
        (out/"fit.json").write_text(json.dumps(dict(info=info,counts=counts,
              input_sha256=hashlib.sha256(body).hexdigest(),seconds=time.monotonic()-start)))
        print(info,flush=True)
        slot=engine._stage(path,info["adapter_id"],q.BASE,final_down=True)
        try:
            evaluate(engine,slot,build,model,out,"candidate")
        finally:
            check(engine._retire(slot),"retire failed")
        after=q.trace(engine,0,[task(c) for c in fixtures()],4)
        check(all(base[p][k]==r[k] for p,r in after.items() for k in ("raw","generated")),"base drift")
        (out/"retired.json").write_text(json.dumps(after))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
