"""Apply the fixed heads without fitting to a new literal-return bank on Metal and CPU."""
import json
from pathlib import Path
import sys
from time import monotonic

import return_replay as trial
from return_replay import check, c, t, MODEL, BUILD, ARMS

KEYS = ("BUFFER_LIMIT","BUFFER_COUNT")
PAIRS = ((729, 361), (2185, 9746), (361, 729))
FORMS = (*trial.FORMS[:2],
         "def limit_value():\n    # Give the value of {key} as a decimal integer literal.\n    return",
         "def stored_setting():\n    \"\"\"Return a hardcoded integer literal for {key}.\"\"\"\n    return")
BACKENDS = ("metal","cpu")


def artifact(source,arm):
    return source/("cycle-1.slie" if arm=="parent" else f"{arm}.slie")


def plan(source):
    check(json.loads((source/"plan.json").read_text())==json.loads(json.dumps(trial.plan())), "input drift")
    paths=[path for arm in ARMS for path in (source/f"{arm}.json",artifact(source,arm))]
    tasks=list(trial.transfer(KEYS,PAIRS,FORMS))
    prior={q for bank in trial.banks().values() for q,n in bank}
    check(len(tasks)==len({q for q,n in tasks})==48 and all(q not in prior for q,n in tasks),"overlap")
    return dict(driver=t.digest(__file__),inputs={str(p):t.digest(p) for p in paths},
                backends=BACKENDS,tasks=tasks,arms=ARMS)


def run(source,out):
    spec=plan(source)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    questions=[q for q,n in spec["tasks"]]
    for backend in BACKENDS:
        with c.Engine(MODEL,backend=backend,slots=2048,concurrency=24,
                      q8=True if backend=="cpu" else None) as engine:
            check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"wrong build")
            for arm in ARMS:
                fit=json.loads((source/f"{arm}.json").read_text())["fit"]
                slot=engine._stage(artifact(source,arm),fit["adapter_id"],fit["parent_id"])
                start=monotonic()
                answers=c.measure(engine,slot,questions[:24])+c.measure(engine,slot,questions[24:])
                seconds=monotonic()-start
                check(not engine.stats()["resident"] and engine._retire(slot),"incomplete drain")
                row=dict(arm=arm,backend=backend,adapter=fit["adapter_id"],answers=answers,seconds=seconds)
                (out/f"{backend}-{arm}.json").write_text(json.dumps(row))
                print(backend,arm,round(seconds,3),flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
