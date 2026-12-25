"""Regrade direct answers from the attenuation screen, including the control."""
import csv
import json
from gap_transfer import (DEST,FOLDER,STEPS,TARGET,PATHS,setup,verify,parse,r,check,transfer,
                          evaluate,range_checks,OUT,fit)
from cumulative_fit import prior


def check_screen():
    results = r.read(FOLDER/"results.json")
    parent,child = PATHS["full"],PATHS["child"]
    paths = {0:parent,1000:child}
    for amount in STEPS:
        path = FOLDER/f"{amount}.slie"
        data = path.read_bytes()
        verify(parent,child,path,amount,dict(source_id=child.read_bytes()[-32:].hex(),
               parent_id=parent.read_bytes()[-32:].hex(),strength=str(amount),
               adapter_id=data[-32:].hex(),recipe_id=data[56:88].hex()))
        paths[amount] = path
    names = {p.read_bytes()[-32:].hex():k for k,p in paths.items()}
    check(len(names)==len(paths),"duplicate version")
    names["base"] = "base"
    for fmt in ("fp32","int8","int4"):
        selected = [d for d in results if d["case"]["fmt"]==fmt]
        with (FOLDER/f"{fmt}.tsv").open() as f:
            table = parse(csv.DictReader(f,delimiter="\t"),[d["case"] for d in selected],names)
        for i,d in enumerate(selected):
            check(d["wins"]==[k for k in sorted(paths) if table[i,k]["rank"]==1] and
                  d["margins"]=={str(k):table[i,k]["margin"] for k in paths},"screen")
            check(table[i,0]["predicted"]==d["case"]["full"] and
                  table[i,1000]["predicted"]==d["case"]["child"],"anchor")
    return results


def audit():
    spec,_ = setup()
    check(r.read(DEST/"plan.json")==spec,"panel")
    screen = check_screen()
    original = list(map(json.loads,(OUT/"report.jsonl").read_text().splitlines()))
    old = list(map(json.loads,fit.REPORT.read_text().splitlines()))
    plan = r.read(OUT/"plan.json")
    rules,memo = {},{}
    def grade(t,line):
        key = tuple(t[:4])
        if key not in rules:
            rules[key] = transfer.specification(t)[1:]
        if (key,line) not in memo:
            def status(fn):
                a,b = [fn(*t[2:4],line,rule,limit=64) for rule in rules[key]]
                check(a==b,"verifier disagreement")
                return a.status
            primary = status(transfer.verify)
            memo[key,line] = primary,primary=="unsupported" and status(range_checks.verify)=="pass"
        return memo[key,line]
    for fmt,d,ancestor in zip(spec["formats"],original,old,strict=True):
        check(d["format"]==ancestor["format"]==fmt,"format")
        control = prior.load(fmt,"full")+r.read(TARGET/"full"/f"{fmt}-fresh.json")
        child = r.read(DEST/f"{fmt}.json")
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
            {x[0] for bank in (control,child) for row in bank for x in row})
        grades,extra = {},{}
        for name,bank in (("full",control),("child",child)):
            labels = [grade(t,transfer.line(row,pieces,n)) for row,t,n in
                      zip(bank,spec["tasks"],spec["lengths"],strict=True)]
            grades[name] = [v for v,_ in labels]
            extra[name] = [i for i,(_,added) in enumerate(labels) if added]
        check(grades["full"]==d["grades"]["full"] and extra["full"]==d["extra"]["full"],"parent")
        result = evaluate(ancestor["grades"]["contrast"],grades,extra,plan["groups"][fmt])
        observations = []
        for entry in screen:
            case = entry["case"]
            if case["fmt"]!=fmt:
                continue
            i = case["i"]
            j = len(case["history"])
            row = child[i]
            same = len(row)>j and [t[0] for t in row[:j]]==case["history"]
            win = spec["amount"] in entry["wins"]
            if same:
                check((row[j][0]==case["target"])==win,"native decision mismatch")
            observations.append(dict(i=i,role=case["role"],same=same,win=win,grade=grades["child"][i]))
        yield dict(format=fmt,results=result,observations=observations,grades=grades,extra=extra)


if __name__=="__main__":
    for row in audit():
        print(json.dumps(row),flush=True)
