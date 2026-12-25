"""Prospective prompt-only gate check using actual mixed-version Metal dispatch."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from context_trial import ROOT, SEEDS, calibration, binding, context_gate, load, read, check, paths, t
from context_features import BUILD, MODEL, c, rr

DISCOVERY=Path("runs/context-trial-01")


def groups():
    keys=("COLUMN_DEPTH","ENTRY_WIDTH")
    forms=(*rr.FORMS[:2],
           "def selected_value():\n    # Supply an integer literal matching {key}.\n    return",
           'def configured_value():\n    """Copy the decimal value of {key} as a literal."""\n    return')
    def build(pairs,names=keys):
        return list(rr.transfer(names,pairs,forms))
    return dict(related=build(((951,528),(526,942),(921,514))),
                contrast=build(((326,874),(476,128),(726,384))),
                same_digit=build(((923,965),(574,521))),
                different_keys=build(((951,528),(326,874)),("CELL_WIDTH","CELL_DEPTH")))


def plan():
    banks=groups()
    old=read(ROOT/"plan.json")["groups"]
    seen={q for bank in old.values() for q,n in bank}
    check(len({q for bank in banks.values() for q,n in bank}-seen)==160,"confirmation overlap")
    files=[__file__,context_gate.__file__,DISCOVERY/"plan.json",ROOT/"plan.json",ROOT/"features.tsv",
           BUILD/"slie",BUILD/"libslie_engine.dylib",MODEL]
    for seed in SEEDS:
        files.extend(paths(seed)[::2])
        files.append(DISCOVERY/f"{seed}-output-prompt-full.json")
    return dict(rule="prompt-full",arm="output",groups=banks,inputs={str(p):t.digest(p) for p in files})


def encode(prompts):
    raw="".join(q.encode().hex()+"\n" for q in prompts)
    data=subprocess.check_output([BUILD/"slie","tokenize-batch",MODEL],input=raw,text=True,timeout=60)
    result=[list(map(int,row.split())) for row in data.splitlines()]
    check(len(prompts)==len(result) and all(result),"missing tokens")
    return result


def features(out,rows):
    head=paths(42)[0].read_bytes()[-32:].hex()
    with (out/"features.tsv").open() as f:
        records=csv.DictReader(f,delimiter="\t")
        result=[]
        for i,tokens in enumerate(rows):
            for name in ("base",head):
                row=next(records)
                check(row["adapter"]==name and int(row["row"])==i and
                      int(row["position"])==len(tokens) and row["target"]=="0","incorrect prompt boundary")
                if name=="base":
                    result.append(tuple(map(float,row["features"].split(","))))
        check(next(records,None) is None,"trailing scores")
    return result


def generate(engine,prompts,versions):
    result=[[] for _ in prompts]
    for start in range(0,len(prompts),24):
        pending={}
        for i in range(start,min(start+24,len(prompts))):
            key=engine._submit(versions[i],prompts[i],8)
            check(key not in pending,"duplicate key")
            pending[key]=i
        for _ in range(256):
            if not pending:
                break
            for event in engine.tick():
                seq=result[pending[event.id]]
                check(event.generated==len(seq)+1<=8,"generation order")
                seq.append([event.token,event.piece.hex(),event.finish])
                if event.finish:
                    del pending[event.id]
        check(not pending and not any(engine.stats()[k] for k in ("active","queued","reserved","resident")),
              "did not drain")
    return result


def run(out):
    check(os.environ.get("SLIE_THREADS")=="4","threads")
    spec=plan()
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    prompts=[q for bank in spec["groups"].values() for q,n in bank]
    rows=encode(prompts)
    data="".join(" ".join(map(str,[len(row),*row,0]))+"\n" for row in rows)
    with (out/"features.tsv").open("x") as f:
        subprocess.run([BUILD/"slie","explain-sequences",MODEL,"--features",paths(42)[0]],
                       input=data,text=True,stdout=f,timeout=400,check=True)
    test=features(out,rows)
    banks,vectors=load()
    x=vectors["prompt"]
    routes={}
    for seed in SEEDS:
        ids=binding(seed,"output","prompt")
        yes,no=calibration(seed,banks)
        gate=context_gate.ContextGate.calibrate([x[i] for i in yes],[x[i] for i in no],fraction=1.,**ids)
        routes[seed]=[gate.accepts(row,**ids) for row in test]
    (out/"routes.json").write_text(json.dumps(routes))
    with c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"library mismatch")
        for seed in SEEDS:
            handles=[]
            try:
                for path in paths(seed)[::2]:
                    raw=path.read_bytes()
                    handles.append(engine._stage(path,raw[-32:].hex(),raw[88:120].hex()))
                check(0 not in handles and len(set(handles))==2,"staging failure")
                for label,versions in [("parent",[handles[0]]*len(test)),("child",[handles[1]]*len(test)),
                                       ("mixed",[handles[active] for active in routes[seed]])]:
                    record=generate(engine,prompts,versions)
                    (out/f"{seed}-{label}.json").write_text(json.dumps(record))
                    print(seed,label,flush=True)
            finally:
                for version in reversed(handles):
                    check(engine._retire(version),"retirement failed")


if __name__=="__main__":
    run(Path(sys.argv[1]))
