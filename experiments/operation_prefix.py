"""Pre-register and fit equal-length verified expression prefixes."""
import os
from pathlib import Path
from hashlib import sha256
import subprocess
import sys
import paired_steps as prev
from paired_steps import check, save, r, fit, TOOL, SEEDS, serialize, identity

ROOT = Path("runs/operation-prefix-01")
WIDTH = 6
NAMES = ("parent","first101","first202","prefix101","prefix202")


def model(name):
    check(name in NAMES,"candidate")
    if name=="parent":
        return prev.prior.previous.selected()
    if name.startswith("first"):
        return prev.model("first",name[-3:])
    return ROOT/("child.slie" if name.endswith("101") else "child.slie.seed-202")


def panels(previous):
    prefix = previous["prefix"]
    prior = set(tuple(t[:4]) for t in previous["tasks"])
    for p in (prev.OLD,prev.SOURCE,prev.old.ROOT,prev.old.OLD):
        data = r.read(p/"plan.json")
        for spec in ([data["spec"]] if "spec" in data else [g["direct"] for g in data["specs"].values()]):
            prior.update(tuple(t[:4]) for t in spec["tasks"])
    direct,retry = [],[]
    for a,b in (("roses","lilies"),("rice","beans"),("net_cost","net_tax"),("west_end","east_end")):
        for k in (2,6,7,9):
            for op,x,y in ((0,b,a),(1,a,b)):
                for single in (False,True):
                    sign = "minus" if op else "plus"
                    q = f"Find {x} {sign} {y}. " + (f"Scale only {y} by {k} before the calculation."
                                                 if single else f"Scale the entire answer by {k} afterwards.")
                    if single:
                        alt = f"First multiply {y} by {k}. " + (f"Subtract this product from {x}." if op
                                                                 else f"Add this product to {x}.")
                    else:
                        alt = (f"Subtract {y} from {x}." if op else f"Add {y} to {x}.")
                        alt += f" Then multiply the answer by {k}."
                    for rows,text in ((direct,q),(retry,alt)):
                        prompt = f'def calculate({a}: int, {b}: int) -> int:\n    """{text}"""\n    return'
                        rows.append([op+2*int(single),k,a,b,prompt])
    keys = {tuple(t[:4]) for t in direct}
    check(len(keys)==64 and keys.isdisjoint(prior),"overlap")
    return {key:dict(prefix=prefix,tasks=rows,lengths=list(map(len,fit.encode([prefix+t[-1] for t in rows]))))
            for key,rows in (("direct",direct),("retry",retry))}


def recipe():
    original,payloads,parent = prev.build()
    check(original==r.read(prev.ROOT/"plan.json"),"previous plan")
    cases,prompts = prev.examples()
    rows = [line for line in payloads["first"].splitlines(keepends=True) if line.startswith(b"keep")]
    for case in cases:
        p = prompts[case["index"]]
        target = case["target"][:WIDTH]
        check(len(target)==WIDTH and 353 in target and (488 in target or 481 in target or 320 in target),"operation")
        rows.append(serialize(["span-at",len(p),len(p),*p,*target]))
    data = b"".join(rows)
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    recipes = {s:sha256(header.replace(b"seed101",b"seed"+s.encode())+data).hexdigest() for s in SEEDS}
    for seed in SEEDS:
        prev.validate("first",seed)
    files = [__file__,prev.__file__,prev.ROOT/"plan.json",prev.ROOT/"report.json",prev.ROOT/"reword.json",
             os.environ["SLIE_LIBRARY"],"experiments/precision_transfer.py","experiments/distill_generate.py",
             "experiments/steps_generate.py",*[model("first"+s) for s in SEEDS]]
    inputs = {**original["inputs"],**{str(p):r.t.digest(p) for p in files}}
    return dict(inputs=inputs,cases=cases,parent=identity(parent),recipes=recipes,panels=panels(original["spec"]),
        width=WIDTH,rule="Both seeds must beat first-only and parent in direct fresh passes and matched repairs, "
        "gain a common new complete pair over parent and lose no earlier or fresh pass. Reject changed cache controls. "
        "Stop before full history if fresh or matched gate fails. Verified retries are separate."),data


def validate(name):
    plan = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==d for p,d in plan["inputs"].items()),"input change")
    path = model(name)
    if name=="parent":
        check(identity(path)==plan["parent"],"parent")
        return
    if name.startswith("first"):
        return prev.validate("first",name[-3:])
    seed = name[-3:]
    tag = "" if seed=="101" else "seed_202_"
    info = {k.removeprefix(tag):v for k,v in r.read(ROOT/"fit.json").items()
            if k.startswith(tag) and not k.removeprefix(tag).startswith("seed_")}
    data = path.read_bytes()
    check(data[24:56].hex()==plan["inputs"][str(r.MODEL)] and data[56:88].hex()==plan["recipes"][seed]==info["recipe_id"]
          and data[88:120].hex()==plan["parent"]==info["parent_id"] and identity(path)==info["adapter_id"],"identity")
    check(int(info["targets"])==24 and int(info["protected_rows"])==1024 and int(info["rank"])==28 and
          0<int(info["steps"])<=24 and 0<=float(info["max_drift"])<1e-4 and
          0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    mode, = sys.argv[1:]
    check(mode in ("run","audit"),"mode")
    plan,data = recipe()
    if mode=="run":
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
        raw = subprocess.check_output([TOOL,r.MODEL,model("prefix101"),"--seed","101","--also-seed","202",*fit.FLAGS,
            "--target-init","--phase-times","--parent",model("parent")],input=data,timeout=600)
        save(ROOT/"fit.json",dict(v.split("\t") for v in raw.decode().splitlines()))
    check(plan==r.read(ROOT/"plan.json"),"plan")
    for name in NAMES[1:]:
        info = validate(name)
        print(name,info["initial_nll"],info["training_nll"])
