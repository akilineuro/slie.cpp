"""Generate a separate synthetic replay bank before fitting any candidate."""
import json
from pathlib import Path
import sys

from stride_update import PARENT, fit, r, check
from stride_update_eval import generate, grade, panel

ROOT = Path("runs/stride-replay-01")


def tasks():
    for left,right in (("books","count"),("points","size"),("labels","num"),("values","amount")):
        for step in range(2,10):
            for mode,verb in (("head","Keep"),("drop","Remove")):
                prompt = (f"def select_sample({left}, {right}):\n"
                          f"    # {verb} the first {right} items of {left}. "
                          f"From the result, take every {step}{ {2:'nd',3:'rd'}.get(step,'th') } item starting at index 0.\n"
                          f"    # Use Python slicing with 0 <= {right} <= len({left}).\n    return")
                yield [mode,step,left,right,prompt]


def disjoint(new,old):
    for key in (lambda t:t[-1],lambda t:tuple(t[:4])):
        keys = set(map(key,new))
        check(len(keys)==len(new) and keys.isdisjoint(map(key,old)),"overlapping replay")


def bank(run):
    base = panel()
    rows = list(tasks())
    disjoint(rows,base["tasks"])
    prompts = fit.encode([base["prefix"]+t[-1] for t in rows])
    spec = dict(prefix=base["prefix"],tasks=rows,lengths=list(map(len,prompts)))
    manifest = dict(spec=spec,inputs={str(p):r.t.digest(p) for p in (__file__,PARENT,r.MODEL,r.BUILD/"slie")})
    dest = ROOT/"replay.json"
    if run:
        ROOT.mkdir(mode=0o700)
        with dest.open("x") as f:
            json.dump(dict(manifest=manifest,bank=generate(PARENT,spec)),f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"bank inputs")
    verdicts,_,lines = grade(spec,dict(parent=saved["bank"]))
    ids = [i for i,v in enumerate(verdicts["parent"]) if v=="pass"]
    check(ids and all(lines["parent"][i].endswith(b"\n") for i in ids),"no complete passes")
    return spec,prompts,saved["bank"],ids


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    spec,_,answers,ids = bank(sys.argv[1]=="run")
    print(ids,sum(len(answers[i]) for i in ids))
