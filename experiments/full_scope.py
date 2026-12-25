"""Compare complete verified suffixes with frozen natural-opening fits."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import monotonic
import natural_scope as old
from natural_scope import OLD, SEEDS, fit, check, save, r, serialize, identity, previous, verify
from slie_cpp.arithmetic_check import grade

ROOT = Path("runs/full-scope-01")
TOOL = Path("build-windows/slie-fit-down")


def windows(decisions):
    spec = r.read(OLD/"plan.json")["spec"]
    tasks = spec["tasks"][:16]
    bank = r.read(OLD/"scope.json")["bank"][:16]
    lines,marks = verify(dict(tasks=tasks,lengths=spec["lengths"][:16]),bank)
    prompts = [spec["prefix"]+t[-1] for t in tasks]
    inputs = fit.encode(prompts)
    options = [[s+"\n" for s in old.alternatives(*t[:4])] for t in tasks]
    encoded = fit.encode(sum(options,[]))
    rows = []
    for i,stem,left,right in decisions:
        check(i==len(rows),"pair order")
        for j,token in ((i,left),(i+1,right)):
            opening = stem+[token]
            if marks[j]=="pass":
                answer = [x[0] for x in bank[j]]
                text = bytes.fromhex(lines[j])
            else:
                check(marks[j]=="wrong","unsupported")
                choices = [(len(ids),k,ids) for k,ids in enumerate(encoded[3*j:3*j+3])
                           if ids[:len(opening)]==opening]
                check(choices,"no continuation")
                _,k,answer = min(choices)
                text = options[j][k].encode()
            check(answer[:len(opening)]==opening and grade(text,*tasks[j][:4])=="pass","target")
            rows.append(dict(prompt=len(inputs[j]),stem=len(stem),ids=answer,keep=marks[j]=="pass",
                             line=text.hex()))
    check(len(rows)==16 and sum(row["keep"] for row in rows)==4,"coverage")
    vocab = old.vocabulary(r.BUILD/"slie",r.MODEL,{t for row in rows for t in row["ids"]})
    payload = []
    for row,p in zip(rows,inputs,strict=True):
        ids = row["ids"]
        data = b"".join(vocab[t][1] for t in ids)
        check(not any(vocab[t][0] for t in ids) and b"\n" in vocab[ids[-1]][1] and
              b"\n" not in b"".join(vocab[t][1] for t in ids[:-1]) and
              data.rstrip(b"\n")+b"\n"==bytes.fromhex(row["line"]),"line round trip")
        payload.append(serialize(["span-at",len(p),len(p)+row["stem"],*p,*ids]))
    return rows,payload


def panel(previous_spec):
    tasks = []
    for a,b in (("cargo_kg","tare_kg"),("blue_count","red_count"),("base_fee","tip_fee"),("steps_up","steps_down")):
        for k in (3,7,4,9):
            for op,x,sign,y in ((0,b,"+",a),(1,a,"-",b)):
                for single in (False,True):
                    what = f"only {y}" if single else "the entire expression"
                    text = f"Compute {x} {sign} {y}, scaling {what} by a factor of {k}."
                    tasks.append([op+2*int(single),k,a,b,f"def compute({a}, {b}):\n    # Both inputs are integers. {text}\n    return"])
    _,_,_,history = old.prior.plan()
    seen = history["tasks"]+r.read(OLD/"plan.json")["spec"]["tasks"]+previous_spec["tasks"]+list(old.prior.tasks())
    check(len({tuple(t[:4]) for t in tasks})==64 and
          {t[-1] for t in tasks}.isdisjoint(t[-1] for t in seen) and
          {tuple(t[:4]) for t in tasks}.isdisjoint(tuple(t[:4]) for t in seen),"overlap")
    prefix = previous_spec["prefix"]
    return dict(tasks=tasks,prefix=prefix,lengths=list(map(len,fit.encode([prefix+t[-1] for t in tasks]))))


def plan():
    prior,body,parent = old.plan()
    check(prior==r.read(old.ROOT/"plan.json"),"prior")
    for seed in SEEDS:
        old.validate(seed)
    rows,payload = windows(prior["decisions"])
    count = sum(len(row["ids"])-row["stem"] for row in rows)
    check(64<count<=256,"target budget")
    body = b"".join([line for line in body.splitlines(keepends=True) if line.startswith(b"keep")]+payload)
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\npaired-windows-v1\nshared-prefix-v1")
    recipes = {s:sha256(header.replace(b"seed101",b"seed"+s.encode())+body).hexdigest() for s in SEEDS}
    files = [__file__,TOOL,old.ROOT/"plan.json",old.ROOT/"fit.json",old.ROOT/"report.json",
             *[old.model(s) for s in SEEDS],"src/fit_down.cpp","src/final_down.cpp","include/slie/final_down.hpp"]
    return dict(spec=panel(prior["spec"]),rows=rows,targets=count,recipes=recipes,
        inputs={**prior["inputs"],**{str(p):r.t.digest(p) for p in files}},
        rule="Gain a common complete pair in both seeds, lose no historical or fresh pass, preserve all cache controls.",
        comparison="Frozen single-token fits on the same 16 prompts and seeds."),body,parent


def model(seed):
    check(seed in SEEDS,"seed")
    return ROOT/("child.slie" if seed=="101" else "child.slie.seed-202")


def validate(seed):
    spec = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==v for p,v in spec["inputs"].items()),"inputs")
    raw = r.read(ROOT/"fit.json")["info"]
    tag = "" if seed=="101" else "seed_202_"
    info = {k.removeprefix(tag):v for k,v in raw.items() if k.startswith(tag) and not k.removeprefix(tag).startswith("seed_")}
    data = model(seed).read_bytes()
    check(data[24:56].hex()==spec["inputs"][str(r.MODEL)] and data[56:88].hex()==spec["recipes"][seed]==info["recipe_id"]
          and data[88:120].hex()==identity(previous.selected())==info["parent_id"] and identity(model(seed))==info["adapter_id"],"identity")
    check(int(info["protected_rows"])==894 and int(info["targets"])==spec["targets"] and int(info["window_pairs"])==8 and
          0<int(info["steps"])<=24 and int(info["rank"])==28 and 0<=float(info["max_drift"])<1e-4 and
          0<float(info["training_nll"])<float(info["initial_nll"]) and
          0<float(info["objective"])<float(info["initial_objective"]),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    manifest,body,parent = plan()
    print("targets",manifest["targets"],flush=True)
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",manifest)
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,model("101"),"--seed","101","--also-seed","202",*fit.FLAGS,
            "--target-init","--pair-windows","--phase-times","--parent",parent],input=body,timeout=1200)
        save(ROOT/"fit.json",dict(info=dict(v.split("\t") for v in raw.decode().splitlines()),seconds=monotonic()-start))
    check(r.read(ROOT/"plan.json")==manifest,"plan")
    for seed in SEEDS:
        info = validate(seed)
        print(seed,info["initial_nll"],info["training_nll"],info["steps"])
