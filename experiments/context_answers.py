"""Capture both possible Metal answers on new probes, retaining historical comparisons."""
import json
from pathlib import Path
import sys

from context_features import BUILD, MODEL, SOURCE, PRIOR, ROWS, DIGITS, SEEDS, CANDIDATES, paths, settings, b, c, check, read, t
from project_step import PREVIOUS

ROOT=Path("runs/context-features-01")
NEW=("negative","distractor","related","unseen")


def history(seed, arm):
    if arm=="parent":
        return [SOURCE/str(seed)/"result.json",b.BLIND/f"{seed}.json",
                PREVIOUS/str(seed)/"original-20/result.json",PREVIOUS/str(seed)/"before.json",
                PRIOR/str(seed)/"parent.json",ROWS/str(seed)/"parent.json"]
    if arm=="digits":
        return [DIGITS/str(seed)/"result.json"]
    return [PRIOR/str(seed)/"freeze-a.json",ROWS/str(seed)/"freeze-a.json"]


def source(seed,arm):
    values=[read(p) for p in history(seed,arm)]
    path=paths(seed)[CANDIDATES.index(arm)]
    check(values[0]["digest"]==t.digest(path)==values[-1]["digest"],"source identity")
    if arm=="parent":
        a,panel,queue,cache,page,node=values
        check(page["digest"]==a["digest"],"PAGE parent")
        return dict(a["answers"],panel=panel["siblings"],queue=queue["before"],cache=cache["answers"][8:],
                    page=page["held"],task=page["fresh"],node=node["reserve"])
    a=values[0]
    return dict(a["answers"],panel=a["blind"],queue=a["after"],cache=a["probe"][8:],
                page=a["held"],task=a["fresh"],node=values[-1]["reserve"])


def setup():
    spec=settings()
    check(read(ROOT/"plan.json")==json.loads(json.dumps(spec)),"changed model or plan")
    files=[__file__,ROOT/"plan.json",*(p for seed in SEEDS for arm in CANDIDATES for p in history(seed,arm))]
    return dict(inputs={str(p):t.digest(p) for p in files},spec=spec)


def run(out):
    info=setup()
    out.mkdir(exist_ok=False,mode=0o700)
    (out/"plan.json").write_text(json.dumps(info))
    banks=info["spec"]["groups"]
    with c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"wrong library")
        for seed in SEEDS:
            for arm,path in zip(CANDIDATES,paths(seed),strict=True):
                old=source(seed,arm)
                check(set(old)==set(banks)-set(NEW) and
                      all(len(old[k])==len(banks[k]) for k in old),"history coverage")
                raw=path.read_bytes()
                fit=dict(parent_id=raw[88:120].hex(),adapter_id=raw[-32:].hex())
                if arm!="parent":
                    check(paths(seed)[0].read_bytes()[-32:]==raw[88:120],"parent mismatch")
                answers={key:b.generate(engine,path,fit,banks[key]) for key in NEW}
                check(not engine.stats()["resident"], "cache residue")
                (out/f"{seed}-{arm}.json").write_text(json.dumps(answers))
                print(seed,arm,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
