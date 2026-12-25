"""Counterbalanced, offline method selection. Fixed synthetic data only."""
from pathlib import Path
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_trial import CONTEXT, scan, indexed, reference, q
from experiments.formula_fit import encode, payload, verify

SPLITS=("fit","primary","confirmation")
ORDERS=tuple(itertools.product((False,True),repeat=2))
# Separate sizes, query shapes and domain names for each panel.
CASES=(
    ("badge numbers",384,"half"),("line numbers",512,"absent"),("seat numbers",640,"late"),
    ("route IDs",384,"first"),("lot numbers",512,"early"),("pixel coordinates",12,"lists"),
    ("invoice IDs",448,"late"),("part codes",576,"half"),("sample IDs",704,"absent"),
    ("bus stops",448,"early"),("room numbers",576,"first"),("tile positions",15,"lists"),
    ("parcel codes",768,"absent"),("shelf numbers",896,"late"),("channel IDs",1152,"half"),
    ("table numbers",768,"first"),("port numbers",896,"early"),("grid points",18,"lists"),
)
DESCRIPTIONS={
    "half":"as many integer queries as entries, half missing and half from the upper half",
    "absent":"512 integer queries, all absent",
    "late":"384 integer queries for the last element",
    "first":"one integer query for the first element",
    "early":"two integer queries for the second element",
    "lists":"queries that are themselves two-element lists of integers",
}
OPTIONS=("keep the list unchanged","build set(keys) once")


def check(ok,why):
    if not ok:
        raise ValueError(why)


def fixture(n,shape):
    keys=list(range(n))
    if shape=="lists":
        return [[i,i+1] for i in keys],[[1,2],[0,0],[1,2]]
    return keys,dict(half=list(range(n//2,n+n//2)),absent=list(range(n,n+512)),
                     late=[n-1]*384,first=[0],early=[1,1])[shape]


def winner(shape):
    return int(shape in ("half","absent","late"))


def validate_cases():
    evidence=[]
    for _,n,shape in CASES:
        keys,queries=fixture(n,shape)
        expected=reference(keys,queries)
        check(scan(keys,queries)==expected,"list implementation failed")
        try:
            check(indexed(keys,queries)==expected,"set implementation failed")
        except TypeError:
            check(shape=="lists","unexpected invalid method")
            evidence.append("set invalid")
            continue
        check(shape!="lists","nested lists unexpectedly supported")
        times=[]
        repeats=3 if winner(shape) else 500
        for i in range(6):
            row=[0,0]
            for j in (i%2,1-i%2):
                method=(scan,indexed)[j]
                start=time.perf_counter_ns()
                for _ in range(repeats):
                    method(keys,queries)
                row[j]=(time.perf_counter_ns()-start)/repeats
            check(2*row[winner(shape)]<row[1-winner(shape)],"ambiguous speed label")
            times.append(row)
        evidence.append(times)
    return evidence


def question(case,mode,swap,reverse):
    subject,n,shape=CASES[case]
    kind="two-element lists of integers" if shape=="lists" else "integers"
    order=(1,0) if reverse else (0,1)
    labels=["AB"[i^swap] for i in range(2)]
    options="\n".join(f"{labels[i]}. {OPTIONS[i]}" for i in order)
    prompt=("Python performance question. "+CONTEXT[mode]+
            f"The list keys contains {n} distinct {kind} representing {subject}. "
            f"Filter using [x for x in queries if x in lookup] with {DESCRIPTIONS[shape]}. "
            "Choose the faster valid lookup including setup. Preserve order and duplicates.\n"+
            options+"\nAnswer with A or B.\nAnswer:")
    return prompt,winner(shape)^swap


def panel():
    rows={}
    for mode in CONTEXT:
        for i in range(len(CASES)):
            for k,order in enumerate(ORDERS):
                prompt,label=question(i,mode,*order)
                rows[f"{mode}/{i}/{k}"]=dict(prompt=prompt,label=label)
    check(len(set(r["prompt"] for r in rows.values()))==len(rows),"duplicate questions")
    return rows


def run_batch(engine,slot,rows,tokens,width):
    output={}
    names=list(rows) if width>1 else list(reversed(rows))
    for i in range(0,len(names),width):
        jobs={engine._submit(slot,rows[name]["prompt"],1):name for name in names[i:i+width]}
        for _ in range(20):
            for e in engine.tick(watch=tokens):
                check(e.generated==1 and e.finish and len(e.logits)==2 and all(map(math.isfinite,e.logits)),
                      "invalid score event")
                output[jobs.pop(e.id)]=dict(scores=list(e.logits),greedy=e.token)
            if not jobs:
                break
        check(not jobs,"missing answer")
    check(not any(engine.stats()[k] for k in ("active","queued","reserved","pending_prefill")),"not drained")
    return output


def selected(record):
    a,b=record["scores"]
    return None if a==b else int(b>a)


def replay(engine,slot,rows,tokens):
    a,b=(run_batch(engine,slot,rows,tokens,w) for w in (4,1))
    check(a.keys()==b.keys()==rows.keys(),"incomplete replay")
    for key in a:
        check(selected(a[key])==selected(b[key]) and a[key]["greedy"]==b[key]["greedy"]
              and max(abs(x-y) for x,y in zip(a[key]["scores"],b[key]["scores"]))<1e-3,
              f"score replay failed {key}")
    return a,b


def fit_rows(rows,base,tokens):
    train,guards={},{}
    for i in range(6):
        for k in range(4):
            key=f"direct/{i}/{k}"
            p,label=rows[key]["prompt"],rows[key]["label"]
            if selected(base[key])==label:
                guards[p]=[tokens[label]]
            else:
                train[p]=" "+"AB"[label]
    check(len(train)+len(guards)==24 and train and guards,"invalid fit partition")
    return train,guards


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run(build,model,out):
    out.mkdir(mode=0o700,exist_ok=False)
    cli,trainer=build/"slie",build/"slie-fit-down"
    rows=panel()
    prompts=[r["prompt"] for r in rows.values()]
    ids=encode(cli,model,[*prompts,*(p+t for p in prompts for t in (" A"," B"))])
    tokens=[ids[prompts[0]+t][-1] for t in (" A"," B")]
    check(len(set(tokens))==2 and all(ids[p+t]==ids[p]+[tok] for p in prompts
          for t,tok in zip((" A"," B"),tokens)),"labels must be single aligned tokens")
    costs=validate_cases()
    def save(name,obj):
        (out/(name+".json")).write_text(json.dumps(obj,allow_nan=False))
    with q.Engine(model,slots=2048,backend="metal",q8=False,concurrency=4) as engine:
        save("plan",dict(cases=CASES,orders=ORDERS,rows=rows,tokens=tokens,costs=costs,
             model=digest(model),engine=digest(engine._lib._name),driver=digest(__file__),
             trainer=digest(trainer),cli=digest(cli),release=False,
             gate="gain all-four cases on both held-out panels versus direct and neutral, no lost decisions"))
        print("frozen",tokens,flush=True)
        base=replay(engine,0,rows,tokens)
        save("base",base)
        train,guards=fit_rows(rows,base[0],tokens)
        body,counts=payload(cli,model,train,guards)
        print("training",counts,flush=True)
        path=out/"candidate.slie"
        start=time.monotonic()
        data=subprocess.check_output([trainer,model,path,"--seed","42","--share-prefix",
                     "--batch-suffixes","--no-loss-stop"],input=body,timeout=600)
        info=dict(line.split("\t") for line in data.decode().splitlines())
        verify(path,info,counts)
        save("fit",dict(info=info,counts=counts,seconds=time.monotonic()-start,
                        input_sha256=hashlib.sha256(body).hexdigest()))
        print(info,flush=True)
        slot=engine._stage(path,info["adapter_id"],q.BASE,final_down=True)
        try:
            save("candidate",replay(engine,slot,rows,tokens))
        finally:
            check(engine._retire(slot),"retire failed")
        check(run_batch(engine,0,rows,tokens,4)==base[0],"frozen model changed after retirement")
        print("base replay passed",flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
