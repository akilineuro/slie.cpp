"""Capture frozen Qwen features without using any reference answer as input."""
import json
import os
from pathlib import Path
import subprocess
import sys

from repair_rows import BUILD, MODEL, SOURCE, PRIOR, SEEDS, b, c, rr, check, plan, read, t

DIGITS=Path("runs/repair-digits-01")
ROWS=Path("runs/repair-rows-01")
CANDIDATES=("parent","digits","output")
POLICIES=("always","exact","half","full")
VIEWS=("prompt","space")


def paths(seed):
    return [SOURCE/str(seed)/"redirect.slie",DIGITS/str(seed)/"child.slie",
            PRIOR/str(seed)/"freeze-a/child.slie"]


def groups(spec):
    previous=spec["previous"]
    prior=previous["prior"]
    old=prior["prior"]
    src=old["source"]
    result=dict(src["source"]["banks"])
    values=dict(zip(t.NAMES,t.PAIRS[1]))
    prose=["".join(f"{k} = {values[k]}\n" for k in order)+q for order,_,q in t.prompts()]
    result.update(controls=[(q,None) for q in t.controls()],prose=[(q,None) for q in prose],
                  panel=src["prior"]["tasks"],queue=src["tasks"],cache=old["fresh"],
                  page=prior["held"],task=previous["fresh"],node=spec["reserve"])
    check(sum(map(len,result.values()))==533,"old workload")
    keys=("COLUMN_DEPTH","ENTRY_WIDTH")
    forms=(*rr.FORMS[:2],
           "def value_copy():\n    # Give the decimal literal corresponding to {key}.\n    return",
           'def value_from_file():\n    """Use the literal integer value of {key}."""\n    return')
    result.update(negative=list(rr.transfer(keys,((314,682),),forms[:2])),
                  distractor=list(rr.transfer(keys,((376,824),(824,376)),forms)),
                  related=list(rr.transfer(keys,((932,518),(518,932)),forms)),
                  unseen=list(rr.transfer(("RING_COUNT","RING_DEPTH"),((981,567),(4826,7391),(567,981)),forms)))
    return result


def settings():
    specs={seed:plan(seed) for seed in SEEDS}
    tasks=groups(specs[42])
    prompts=[q for bank in tasks.values() for q,_ in bank]
    check(len(prompts)==len(set(prompts))==653,"overlapping prompts")
    files=[__file__,BUILD/"slie",BUILD/"libslie_engine.dylib",MODEL]
    for seed in SEEDS:
        check(read(ROWS/str(seed)/"plan.json")==json.loads(json.dumps(specs[seed])), "old inputs")
        check(groups(specs[seed])==tasks,"different prompts")
        files.extend(paths(seed))
        files.append(ROWS/str(seed)/"plan.json")
    return dict(groups=tasks,views=VIEWS,policies=POLICIES,models=CANDIDATES,
                inputs={str(p):t.digest(p) for p in files})


def encode(spec):
    prompts=[q for bank in spec["groups"].values() for q,_ in bank]
    raw="".join(q.encode().hex()+"\n" for q in prompts)
    ids=subprocess.check_output([BUILD/"slie","tokenize-batch",MODEL],input=raw,text=True,timeout=60)
    rows=[list(map(int,line.split())) for line in ids.splitlines()]
    check(len(rows)==len(prompts) and all(rows),"missing tokens")
    return rows


def capture(out):
    check(os.environ.get("SLIE_THREADS")=="4","threads")
    spec=settings()
    out.mkdir(exist_ok=False,mode=0o700)
    (out/"plan.json").write_text(json.dumps(spec))
    rows=encode(spec)
    # The fixed space and placeholder are identical for all prompts. Causal
    # features are recorded before each of those tokens is consumed.
    data="".join(" ".join(map(str,[len(row),*row,220,0]))+"\n" for row in rows)
    with (out/"features.tsv").open("x") as handle:
        subprocess.run([BUILD/"slie","explain-sequences",MODEL,"--features",paths(42)[0]],
                       text=True,input=data,stdout=handle,check=True,timeout=900)
    print(len(rows),flush=True)


if __name__=="__main__":
    capture(Path(sys.argv[1]))
