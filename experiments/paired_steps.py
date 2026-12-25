"""Control and later-correction fits with matched whole and term examples."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import monotonic
import distill_fit as prior
from distill_fit import ROOT as OLD, SEEDS, TOOL, check, fit, identity, save, serialize, r, checked
from distill_panel import SOURCE, PREV, old
from slie_cpp.correction_steps import shared_steps

ROOT = Path("runs/paired-steps-01")
ARMS = ("first","later")


def panel():
    prefix = prior.specs()["train"]["direct"]["prefix"]
    _,_,_,history = old.prior.plan()
    seen = history["tasks"]+list(old.prior.tasks())+r.read(PREV/"plan.json")["spec"]["main"]["tasks"]
    for folder in (old.OLD,old.ROOT,SOURCE):
        seen += r.read(folder/"plan.json")["spec"]["tasks"]
    for group in prior.specs().values():
        seen += group["direct"]["tasks"]
    rows = []
    for a,b in (("apples","pears"),("east","west"),("base_pay","extra_pay"),("red_ink","blue_ink")):
        for k in (3,5,4,8):
            for op,x,sign,y in ((0,b,"+",a),(1,a,"-",b)):
                for single in (False,True):
                    detail = f"Multiply only {y} by {k} first." if single else f"Multiply the entire result by {k}."
                    prompt = f'def calculate({a}: int, {b}: int) -> int:\n    """Evaluate {x} {sign} {y}. {detail}"""\n    return'
                    rows.append([op+2*int(single),k,a,b,prompt])
    keys = {tuple(t[:4]) for t in rows}
    check(len(keys)==64 and keys.isdisjoint(tuple(t[:4]) for t in seen),"overlap")
    return dict(prefix=prefix,tasks=rows,lengths=list(map(len,fit.encode([prefix+t[-1] for t in rows]))))


def examples():
    spec = prior.specs()["train"]
    base = prior.baseline("train",False)
    direct = spec["direct"]
    texts = [direct["prefix"]+t[-1] for t in direct["tasks"]]
    prompts = fit.encode(texts)
    marks = {k:checked(spec[k],v) for k,v in base.items()}
    report = r.read(OLD/"report.json")
    traces = []
    for seed in SEEDS:
        prior.validate(seed)
        path = OLD/seed/"current.json"
        check(r.t.digest(path)==report["reports"][seed]["trace"],"previous binding")
        bank = r.read(path)["bank"][:64]
        traces.append((bank,checked(direct,bank)))
    coverage = r.read(OLD/"coverage-plan.json")
    extra = r.read(OLD/"coverage-answers.json")
    check(extra["plan"]==r.t.digest(OLD/"coverage-plan.json") and
          r.t.digest(OLD/"coverage-answers.json")==r.read(OLD/"coverage.json")["trace"],"coverage binding")
    eligible = {}
    for label,tasks,bank,indices,verdicts in (
        ("reword",spec["restated"]["tasks"],base["restated"],range(64),marks["restated"]),
        ("extra",coverage["spec"]["tasks"],extra["bank"],coverage["ids"],checked(coverage["spec"],extra["bank"]))):
        for task,row,i,v in zip(tasks,bank,indices,verdicts,strict=True):
            check(task[:4]==direct["tasks"][i][:4],"different task")
            if v=="pass" and marks["direct"][i]=="wrong":
                check(i not in eligible,"ambiguous target")
                check(not bytes.fromhex("".join(t[1] for t in row)).partition(b"\n")[2].strip(),"hidden content")
                eligible[i] = row
    pairs = [i for i in range(0,64,2) if i in eligible and i+1 in eligible]
    check(pairs==[16,42],"matched training subset")
    result = []
    def ids(row):
        return tuple(v[0] for v in row)
    for i in pairs:
        a,b = direct["tasks"][i:i+2]
        check(a[0] in (0,1) and b[0]==a[0]+2 and a[1:4]==b[1:4],"contrast")
        for j in (i,i+1):
            check(all(m[j]=="wrong" for _,m in traces),"not a replicated failure")
            target = ids(eligible[j])
            offsets = shared_steps(ids(base["direct"][j]),target,tuple(ids(bank[j]) for bank,_ in traces))
            result.append(dict(index=j,steps=list(offsets),target=list(target)))
    return result,prompts


def build():
    cases,prompts = examples()
    orig,body,parent = prior.build()
    check(orig==r.read(OLD/"fit-plan.json"),"prior recipe")
    guards = [line for line in body.splitlines(keepends=True) if line.startswith(b"keep")]
    files = [__file__,TOOL,r.MODEL,parent,"python/slie_cpp/correction_steps.py",
             OLD/"plan.json",OLD/"fit-plan.json",OLD/"report.json",OLD/"coverage-plan.json",
             OLD/"coverage-answers.json",OLD/"train-restated.json",OLD/"train-direct.json",
             *[OLD/s/"current.json" for s in SEEDS]]
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    payloads,recipes = {},{}
    for arm in ARMS:
        rows = []
        for case in cases:
            p = prompts[case["index"]]
            for j in case["steps"][:1 if arm=="first" else 2]:
                rows.append(serialize(["span-at",len(p),len(p)+j,*p,*case["target"][:j+1]]))
        payloads[arm] = b"".join(guards+rows)
        recipes[arm] = {s:sha256(header.replace(b"seed101",b"seed"+s.encode())+payloads[arm]).hexdigest() for s in SEEDS}
    return dict(inputs={str(p):r.t.digest(p) for p in files},cases=cases,spec=panel(),parent=identity(parent),
        recipes=recipes,rule="Both later fits must repair more matched examples than their first-only controls and acquire a common new free test pair over the parent. Reject any lost pass or changed cache control."),payloads,parent


def model(arm,seed):
    check(arm in ARMS and seed in SEEDS,"arm")
    return ROOT/arm/("child.slie" if seed=="101" else "child.slie.seed-202")


def validate(arm,seed):
    plan = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==d for p,d in plan["inputs"].items()),"inputs")
    tag = "" if seed=="101" else "seed_202_"
    raw = r.read(ROOT/arm/"fit.json")["info"]
    info = {k.removeprefix(tag):v for k,v in raw.items() if k.startswith(tag) and not k.removeprefix(tag).startswith("seed_")}
    path = model(arm,seed)
    data = path.read_bytes()
    check(data[24:56].hex()==plan["inputs"][str(r.MODEL)] and data[56:88].hex()==plan["recipes"][arm][seed]==info["recipe_id"]
          and data[88:120].hex()==plan["parent"]==info["parent_id"] and identity(path)==info["adapter_id"],"identity")
    check(int(info["targets"])==sum(len(c["steps"]) if arm=="later" else 1 for c in plan["cases"]) and
          int(info["protected_rows"])==1024 and int(info["rank"])==28 and 0<int(info["steps"])<=24 and
          0<=float(info["max_drift"])<1e-4 and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    mode, = sys.argv[1:]
    check(mode in ("run","audit"),"mode")
    plan,payloads,parent = build()
    print(plan["cases"],flush=True)
    if mode=="run":
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
    check(plan==r.read(ROOT/"plan.json"),"plan")
    for arm in ARMS:
        if mode=="run":
            (ROOT/arm).mkdir(mode=0o700)
            start = monotonic()
            raw = subprocess.check_output([TOOL,r.MODEL,model(arm,"101"),"--seed","101","--also-seed","202",*fit.FLAGS,
                    "--target-init","--phase-times","--parent",parent],input=payloads[arm],timeout=600)
            save(ROOT/arm/"fit.json",dict(info=dict(v.split("\t") for v in raw.decode().splitlines()),seconds=monotonic()-start))
        for seed in SEEDS:
            info = validate(arm,seed)
            print(arm,seed,info["training_nll"],flush=True)
