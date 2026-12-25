"""Generate each model's answers independently, validate and grade without retries first."""
import sys
from operation_prefix import ROOT, NAMES, SEEDS, check, save, r, model, validate, prev
from steps_generate import generate, base, replay
from steps_eval import blind, checked, compare, pairs


def panels(plan):
    return dict(**plan["panels"],train=prev.prior.specs()["train"]["direct"],
                previous=r.read(prev.ROOT/"plan.json")["spec"])


def collect(name,run):
    validate(name)
    plan = r.read(ROOT/"plan.json")
    specs = panels(plan)
    prefix = specs["train"]["prefix"]
    check(all(s["prefix"]==prefix and len(s["tasks"])==64 for s in specs.values()),"panels")
    spec = dict(prefix=prefix,**{k:sum((s[k] for s in specs.values()),[]) for k in ("tasks","lengths")})
    folder = ROOT/name
    path = folder/"traces.json"
    inputs = {str(p):r.t.digest(p) for p in (__file__,ROOT/"plan.json",model(name),
              "experiments/paired_start_eval.py","experiments/arithmetic_predict.py",
              "python/slie_cpp/arithmetic_check.py","python/slie_cpp/formula_checks.py",
              "experiments/audit_transfer_retry.py","experiments/natural_eval.py")}
    if run:
        folder.mkdir(mode=0o700)
        save(path,dict(inputs=inputs,bank=generate(model(name),spec)))
    data = r.read(path)
    check(inputs==data["inputs"] and len(data["bank"])==256,"trace")
    control = {}
    if name.startswith("prefix"):
        source = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
        control = replay(folder,source,sum(source["pairs"],[]),run,model(name))
        check(set(control)=={"fp32","int8"} and sum(v["protected"] for v in control.values())==19,"controls")
    return data["bank"],control


def grade(name,bank,control):
    plan = r.read(ROOT/"plan.json")
    result = dict(trace=r.t.digest(ROOT/name/"traces.json"),controls=control)
    for j,(label,spec) in enumerate(panels(plan).items()):
        rows = bank[64*j:64*(j+1)]
        values = blind(spec,rows)
        check(values["marks"]==checked(spec,rows),"independent checker")
        result[label] = values
    if name in NAMES[:3]:
        old = r.read(prev.ROOT/"report.json")
        check(result["previous"]["marks"]==old["reports"][name]["blind"]["marks"] and
              result["train"]["marks"]==old["marks"][name]["train-direct"],"control reproduction")
    result["matched"] = [result["train"]["marks"][c["index"]] for c in plan["cases"]]
    direct,alt = (result[k]["marks"] for k in ("direct","retry"))
    merged = [y if x=="wrong" and y=="pass" else x for x,y in zip(direct,alt,strict=True)]
    extra = [i for i,v in enumerate(direct) if v=="wrong"]
    result["fallback"] = dict(change=compare(direct,merged),pairs=pairs(merged),extra=len(extra),
        positions=sum(plan["panels"]["retry"]["lengths"][i]-2048+len(bank[64+i])-1 for i in extra))
    print(name,result["matched"],direct.count("pass"),len(pairs(direct)),merged.count("pass"),flush=True)
    return result


def evaluate(run):
    rows = {n:grade(n,*collect(n,False)) for n in NAMES}
    parent = rows["parent"]
    for name,row in rows.items():
        row["changes"] = {key:compare(parent[key]["marks"],row[key]["marks"])
                          for key in ("train","previous","direct","retry")}
    shared = set.intersection(*(set(rows["prefix"+s]["direct"]["pairs"]) for s in SEEDS))
    shared -= set(parent["direct"]["pairs"])
    passed = bool(shared)
    for seed in SEEDS:
        trial,control = rows["prefix"+seed],rows["first"+seed]
        passed &= all(trial["matched"].count("pass")>base_row["matched"].count("pass") and
                      trial["direct"]["marks"].count("pass")>base_row["direct"]["marks"].count("pass")
                      for base_row in (control,parent))
        passed &= not any(d["losses"] for d in trial["changes"].values())
        passed &= not any(v["changed"] for v in trial["controls"].values())
    result = dict(reports=rows,shared=sorted(shared),eligible_for_history=passed)
    path = ROOT/"screen.json"
    if run:
        check(not path.exists(),"existing report")
        save(path,result)
    check(result==r.read(path),"audit")
    print("eligible for history",passed)


if __name__=="__main__":
    mode,*args = sys.argv[1:]
    if mode=="generate":
        name, = args
        grade(name,*collect(name,True))
    else:
        check(mode in ("run","audit") and not args,"mode")
        evaluate(mode=="run")
