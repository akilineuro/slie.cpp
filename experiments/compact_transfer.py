"""Secondary arithmetic comparison on frozen models, new names, wording and constants."""
import sys
from compact_math import ROOT, verify, settings, fit, generate, r, check, save, selected
from compact_continue import CHILD, validate
from arithmetic_panel import tasks
from slie_cpp.arithmetic_check import grade


def cases():
    for a,b in (("delta","tax"),("rent","fee"),("radius","scale"),("height","width")):
        for k in (2,5,9):
            for op,(description,answer) in enumerate((
                (f"the sum of {a} and {b}, scaled by {k}",f"{k} * ({a} + {b})"),
                (f"{k} times the result of subtracting {b} from {a}",f"{k} * ({a} - {b})"),
                (f"{b} plus the product of {a} and {k}",f"{b} + {a} * {k}"),
                (f"{a} minus the product of {b} and {k}",f"{a} - {b} * {k}"),
                (f"{k} more than {a} times {b}",f"{k} + {a} * {b}"),
                (f"{k} less than {a} times {b}",f"{a} * {b} - {k}"),
                (f"the product of {b} and the sum of {k} and {a}",f"({k} + {a}) * {b}"),
                (f"the product of {a} and the result of subtracting {k} from {b}",f"({b} - {k}) * {a}"))):
                prompt = f"def evaluate({a}, {b}):\n    # Given two integers, return {description}.\n    return"
                check(grade(f" {answer}\n".encode(),op,k,a,b)=="pass","reference expression")
                yield [op,k,a,b,prompt]


def trial(run):
    original,_,_ = settings()
    prior = original["tasks"]+list(tasks())
    rows = list(cases())
    for key in (lambda t:t[-1],lambda t:tuple(t[:4])):
        values = set(map(key,rows))
        check(len(values)==96 and values.isdisjoint(map(key,prior)),"panel overlap")
    prompts = fit.encode([original["prefix"]+v[-1] for v in rows])
    check(len(set(map(tuple,prompts)))==96,"token collision")
    spec = dict(prefix=original["prefix"],tasks=rows,lengths=list(map(len,prompts)))
    models = dict(parent=selected(),update=CHILD)
    validate(r.read(ROOT/"fit-plan.json"))
    paths = [__file__,r.MODEL,*models.values(),"python/slie_cpp/arithmetic_check.py","experiments/arithmetic_predict.py"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in paths},spec=spec,
                criterion="Report paired changes for every operation and coefficient. No fitting or selection.")
    dest = ROOT/"secondary-plan.json"
    if run:
        save(dest,plan)
    check(r.read(dest)==plan,"secondary inputs")
    reports = {}
    for name,path in models.items():
        file = ROOT/f"secondary-{name}.json"
        if run:
            save(file,dict(plan=r.t.digest(dest),bank=generate(path,spec)))
        data = r.read(file)
        check(data["plan"]==r.t.digest(dest),"trace manifest")
        _,grades = verify(spec,data["bank"])
        reports[name] = dict(marks=grades,trace=r.t.digest(file))
    def summary(ids):
        p,q = [{i for i in ids if reports[k]["marks"][i]=="pass"} for k in models]
        return dict(before=len(p),after=len(q),gained=sorted(q-p),lost=sorted(p-q))
    reports["overall"] = summary(range(96))
    for j,label in enumerate(("operation","coefficient")):
        reports[label] = {str(v):summary([i for i,t in enumerate(rows) if t[j]==v])
                          for v in sorted({t[j] for t in rows})}
    if run:
        save(ROOT/"secondary-report.json",reports)
    check(r.read(ROOT/"secondary-report.json")==reports,"secondary disagreement")
    print(reports["overall"],reports["coefficient"])


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    trial(sys.argv[1]=="run")
