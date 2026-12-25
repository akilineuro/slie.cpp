"""Train on the first divergent token from a verified restatement of a failed task."""
from hashlib import sha256
import subprocess
import sys
from time import monotonic
from distill_panel import ROOT, TOOL, check, save, r, fit, specs, baseline
from full_scope import previous, serialize, identity, SEEDS
from audit_transfer_retry import grid
from arithmetic_predict import verify


def checked(panel,bank):
    lines,marks = verify(panel,bank)
    for task,line,mark in zip(panel["tasks"],lines,marks,strict=True):
        check(grid(task,bytes.fromhex(line))=={"wrong":"fail","pass":"pass","unsupported":"unknown"}[mark],
              "checker disagreement")
    return marks


def allocation(lengths,budget):
    counts = [0]*len(lengths)
    for j in range(max(lengths,default=0)):
        for i,n in enumerate(lengths):
            if not budget:
                return counts
            if j<n:
                counts[i]+=1
                budget-=1
    return counts


def training():
    spec = specs()["train"]
    banks = baseline("train",False)
    marks = {name:checked(spec[name],bank) for name,bank in banks.items()}
    direct = spec["direct"]
    prompts = fit.encode([direct["prefix"]+t[-1] for t in direct["tasks"]])
    keep,targets,selected = [],[],[]
    for i,p in enumerate(prompts):
        check(direct["tasks"][i][:4]==spec["restated"]["tasks"][i][:4],"task mismatch")
        actual,desired = [[v[0] for v in banks[key][i]] for key in ("direct","restated")]
        if marks["direct"][i]=="pass":
            keep.append((i,p,actual))
        if marks["direct"][i]!="wrong" or marks["restated"][i]!="pass":
            continue
        # Only the causal input before the first divergence and the single
        # verified target enter the optimizer. Reject hidden trailing content.
        raw = bytes.fromhex("".join(t[1] for t in banks["restated"][i]))
        check(not raw.partition(b"\n")[2].strip(),"extra answer content")
        j = next((j for j,(x,y) in enumerate(zip(actual,desired)) if x!=y),None)
        check(j is not None,"no token difference")
        selected.append([i,j,actual[j],desired[j]])
        targets.append(serialize(["span-at",len(p),len(p)+j,*p,*actual[:j],desired[j]]))
    check(0<len(targets)<=64 and keep,"cohort")
    counts = allocation([len(t) for _,_,t in keep],65)
    guards = [serialize(["keep-at-int4",len(p),len(p),*p,*tokens[:n-1]])
              for (_,p,tokens),n in zip(keep,counts,strict=True) if n]
    return selected,[[i,n] for (i,_,_),n in zip(keep,counts,strict=True)],guards+targets


def build():
    selected,protected,extra = training()
    print("selected",len(selected),"initial passes",len(protected),flush=True)
    base,body,parent = previous.build(False)
    previous.validate(base)
    guards = [v for v in body.splitlines(keepends=True) if v.startswith(b"keep")]
    payload = b"".join(guards+extra)
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    recipes = {s:sha256(header.replace(b"seed101",b"seed"+s.encode())+payload).hexdigest() for s in SEEDS}
    files = [__file__,ROOT/"plan.json",ROOT/"train-direct.json",ROOT/"train-restated.json",parent,TOOL,r.MODEL]
    return dict(inputs={str(p):r.t.digest(p) for p in files},selected=selected,protected=protected,
                rows=894+2*sum(n for _,n in protected),parent=identity(parent),recipes=recipes),payload,parent


def model(seed):
    check(seed in SEEDS,"seed")
    return ROOT/("child.slie" if seed=="101" else "child.slie.seed-202")


def validate(seed):
    plan = r.read(ROOT/"fit-plan.json")
    check(all(r.t.digest(k)==v for k,v in plan["inputs"].items()),"fit inputs")
    tag = "" if seed=="101" else "seed_202_"
    raw = r.read(ROOT/"fit.json")["info"]
    info = {k.removeprefix(tag):v for k,v in raw.items() if k.startswith(tag) and not k.removeprefix(tag).startswith("seed_")}
    data = model(seed).read_bytes()
    check(data[24:56].hex()==plan["inputs"][str(r.MODEL)] and data[56:88].hex()==plan["recipes"][seed]==info["recipe_id"]
          and data[88:120].hex()==plan["parent"]==info["parent_id"] and identity(model(seed))==info["adapter_id"],"identity")
    check(int(info["protected_rows"])==plan["rows"] and int(info["targets"])==len(plan["selected"]) and
          0<int(info["steps"])<=24 and int(info["rank"])==28 and 0<=float(info["max_drift"])<1e-4 and
          0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,body,parent = build()
    if sys.argv[1]=="run":
        save(ROOT/"fit-plan.json",plan)
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,model("101"),"--seed","101","--also-seed","202",*fit.FLAGS,
            "--target-init","--phase-times","--parent",parent],input=body,timeout=600)
        save(ROOT/"fit.json",dict(info=dict(v.split("\t") for v in raw.decode().splitlines()),seconds=monotonic()-start))
    check(r.read(ROOT/"fit-plan.json")==plan,"plan")
    for seed in SEEDS:
        info = validate(seed)
        print(seed,info["initial_nll"],info["training_nll"],info["steps"])
