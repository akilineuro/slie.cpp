"""A reserved Metal test comparing fixed sibling and original fits, without training."""
import json
from pathlib import Path
import sys
import sibling_replay as sibling
from replay_cycles import SEEDS, check, rr, t, c, BUILD, MODEL
from audit_replay_cycles import artifact

KEYS=("PANEL_COUNT","PANEL_DEPTH")
PAIRS=((693,852),(3174,5928),(852,693))
FORMS=(*rr.FORMS[:2],
       "def param():\n    # Write the integer literal specified by {key}.\n    return",
       "def read():\n    \"\"\"Use the configured {key} as a decimal literal.\"\"\"\n    return")
ARMS=("parent","original","siblings")


def sources(root,alternate,seed):
    folder=root/str(seed)
    return [(folder/f"{i}.json",artifact(folder,i)) for i in (0,1)]+[
        (alternate/str(seed)/"result.json",alternate/str(seed)/"redirect.slie")]


def plan(root,alternate):
    tasks=list(rr.transfer(KEYS,PAIRS,FORMS))
    files=[path for seed in SEEDS for pair in sources(root,alternate,seed) for path in pair]
    check(len(set(q for q,_ in tasks))==48 and not set(dict(tasks)).intersection(
        q for bank in sibling.trial.tasks().values() for q,_ in bank),"task overlap")
    return dict(driver=t.digest(__file__),inputs={str(p):t.digest(p) for p in files},
                tasks=tasks,arms=ARMS,seeds=SEEDS)


def run(root,alternate,out):
    spec=plan(root,alternate)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    prompts=[q for q,_ in spec["tasks"]]
    with c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"wrong library")
        for seed in SEEDS:
            data={}
            for arm,(result,path) in zip(ARMS,sources(root,alternate,seed),strict=True):
                fit=json.loads(result.read_text())["fit"]
                slot=engine._stage(path,fit["adapter_id"],fit["parent_id"])
                data[arm]=c.measure(engine,slot,prompts[:24])+c.measure(engine,slot,prompts[24:])
                check(not engine.stats()["resident"] and engine._retire(slot),"did not drain")
            (out/f"{seed}.json").write_text(json.dumps(data))
            print(seed,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
