"""Test one common training-selected strength with unforced generation."""
import sys
from prefix_strength import DEST, GRID, ROOT, SEEDS, model, r, save, check, prev
from prefix_trial import generate, panels, blind, checked, compare, base, replay

OUT = DEST/"free"
ARMS = ("parent",*SEEDS)


def select(report):
    def quality(n):
        rows = [report[s][str(n)] for s in SEEDS]
        shared = set.intersection(*(set(v["exact"]) for v in rows))
        return (sum(a in shared and b in shared for a,b in ((16,17),(42,43))),len(shared),-n)
    return max(GRID,key=quality)


def freeze():
    plan = r.read(ROOT/"plan.json")
    amount = select(r.read(DEST/"report.json"))
    paths = {"parent":model("parent"),**{s:model("prefix"+s) if amount==1000 else DEST/f"{s}-{amount}.slie" for s in SEEDS}}
    prior = panels(plan)
    prefix = prior["train"]["prefix"]
    rows = []
    for a,b in (("peaches","plums"),("silk","wool"),("tray_one","tray_two"),("cash_in","cash_out")):
        for k in (2,4,6,9):
            for op,x,y in ((0,b,a),(1,a,b)):
                desc = f"Subtract {y} from {x}" if op else f"Add {y} to {x}"
                for single in (False,True):
                    clause = f"multiply only {y} by {k} first" if single else f"then multiply the result by {k}"
                    text = f'def calculate({a}: int, {b}: int) -> int:\n    """{desc}, {clause}."""\n    return'
                    rows.append([op+2*int(single),k,a,b,text])
    keys = {tuple(t[:4]) for t in rows}
    check(len(keys)==64 and keys.isdisjoint(tuple(t[:4]) for p in prior.values() for t in p["tasks"]),"overlap")
    new = dict(tasks=rows,prefix=prefix,lengths=list(map(len,prev.fit.encode([prefix+t[-1] for t in rows]))))
    files = [__file__,ROOT/"plan.json",ROOT/"screen.json",DEST/"report.json",DEST/"plan.json",
             "experiments/prefix_trial.py","experiments/prefix_strength.py",*paths.values()]
    return dict(inputs={str(p):r.t.digest(p) for p in files},amount=amount,new=new,
        rule="Both seeds must retain every pass on prior panels, keep cache controls, repair a matched pair, "
             "and gain direct passes with a shared new complete pair and no lost passes before full history."),paths


def evaluate(mode):
    plan,paths = freeze()
    if mode=="run":
        OUT.mkdir(mode=0o700)
        save(OUT/"plan.json",plan)
    check(r.read(OUT/"plan.json")==plan,"plan")
    previous = r.read(ROOT/"plan.json")
    check(all(r.t.digest(k)==v for k,v in previous["inputs"].items()),"prior inputs")
    prior = panels(previous)
    original = r.read(ROOT/"screen.json")["reports"]["parent"]
    reports = {}
    for name in ARMS:
        parts = {"new":plan["new"]}
        if name!="parent":
            parts.update(prior)
        spec = dict(prefix=parts["new"]["prefix"],**{k:sum((s[k] for s in parts.values()),[]) for k in ("tasks","lengths")})
        folder = OUT/name
        dest = folder/"traces.json"
        binding = dict(plan=r.t.digest(OUT/"plan.json"),model=r.t.digest(paths[name]))
        if mode=="run":
            folder.mkdir(mode=0o700)
            save(dest,dict(binding=binding,bank=generate(paths[name],spec)))
        data = r.read(dest)
        check(data["binding"]==binding and len(data["bank"])==64*len(parts),"traces")
        row = dict(trace=r.t.digest(dest),changes={})
        for j,(label,p) in enumerate(parts.items()):
            bank = data["bank"][64*j:64*(j+1)]
            row[label] = blind(p,bank)
            check(row[label]["marks"]==checked(p,bank),"independent labels")
            if name!="parent":
                before = reports["parent"] if label=="new" else original
                row["changes"][label] = compare(before[label]["marks"],row[label]["marks"])
        if name!="parent":
            source = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
            row["controls"] = replay(folder,source,sum(source["pairs"],[]),mode=="run",paths[name])
            check(sum(x["protected"] for x in row["controls"].values())==19,"controls")
            row["matched"] = [row["train"]["marks"][c["index"]] for c in previous["cases"]]
        print(name,row.get("matched"),row["new"]["marks"].count("pass"),row["new"]["pairs"],flush=True)
        reports[name] = row
    shared = set.intersection(*(set(reports[s]["new"]["pairs"]) for s in SEEDS))-set(reports["parent"]["new"]["pairs"])
    passed = bool(shared)
    for s in SEEDS:
        row = reports[s]
        passed &= all(not d["losses"] for d in row["changes"].values()) and bool(row["changes"]["new"]["gains"])
        passed &= any(row["matched"][i:i+2]==["pass","pass"] for i in (0,2))
        passed &= not any(v["changed"] for v in row["controls"].values())
    result = dict(reports=reports,shared=sorted(shared),eligible_for_history=passed)
    if mode=="run":
        save(OUT/"report.json",result)
    check(r.read(OUT/"report.json")==result,"audit")


if __name__=="__main__":
    mode, = sys.argv[1:]
    check(mode in ("run","audit"),"mode")
    evaluate(mode)
