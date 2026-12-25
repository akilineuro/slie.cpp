"""Cross-task warning replication on synthetic integer expressions."""
import json
import os
from pathlib import Path
import sys
from stride_warning_panel import generate, panel
from stride_margin import PARENT, FULL, artifact, identity, fit, check, r
from hashlib import sha256

ROOT = Path("runs/arithmetic-warning-01")
LOW = artifact(50)


def tasks():
    for a,b in (("left","right"),("cost","count"),("x","y"),("rows","cols")):
        for k in (2,5,9):
            for op,description in enumerate((
                f"Add {a} and {b}, then multiply the sum by {k}.",
                f"Subtract {b} from {a}, then multiply the difference by {k}.",
                f"Multiply {a} by {k}, then add {b}.",
                f"Multiply {b} by {k}, then subtract it from {a}.",
                f"Multiply {a} and {b}, then add {k}.",
                f"Multiply {a} and {b}, then subtract {k}.",
                f"Add {k} to {a}, then multiply the result by {b}.",
                f"Subtract {k} from {b}, then multiply the result by {a}.")):
                text = (f"def calculate({a}, {b}):\n    # Both arguments are integers. "
                        f"{description}\n    return")
                yield [op,k,a,b,text]


def collect(run=False):
    prefix = panel()["prefix"]
    cases = list(tasks())
    prompts = fit.encode([prefix+c[-1] for c in cases])
    check(len(set(c[-1] for c in cases))==len(cases)==96,"coverage")
    spec = dict(tasks=cases,prefix=prefix,lengths=list(map(len,prompts)))
    paths = [__file__,PARENT,LOW,FULL,r.MODEL,r.BUILD/"slie",os.environ["SLIE_LIBRARY"],
             "python/slie_cpp/margin_warning.py","experiments/stride_warning_predict.py","build-warning/slie"]
    plan = dict(spec=spec,inputs={str(p):r.t.digest(p) for p in paths},
                rule="unchanged 50 per mille projection vs equal-size weakest parent margins",
                cohort="parent and partial both pass on identical token paths",
                outcome="loss of polynomial equivalence for first complete return line at full strength")
    parent = identity(PARENT)
    recipe = f"scale-down-delta-v1/{parent}/{identity(FULL)}/50\n".encode()
    check(FULL.read_bytes()[88:120].hex()==LOW.read_bytes()[88:120].hex()==parent and
          LOW.read_bytes()[56:88]==sha256(recipe).digest(),"adapter lineage")
    if run:
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
    check(r.read(ROOT/"plan.json")==plan,"inputs")
    banks = {}
    for name,path in (("parent",PARENT),("low",LOW)):
        dest = ROOT/f"{name}.json"
        if run:
            with dest.open("x") as f:
                json.dump(dict(adapter=r.t.digest(path),bank=generate(path,spec)),f)
            print(name,flush=True)
        saved = r.read(dest)
        check(saved["adapter"]==r.t.digest(path),"adapter")
        banks[name] = saved["bank"]
    return spec,prompts,banks


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    collect(sys.argv[1]=="run")
