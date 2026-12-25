"""Measure independent integer-arithmetic transfer before and after compression."""
import sys
from compact_eval import ROOT as SOURCE, selected, panel, TIP, generate, r, check, save
from arithmetic_predict import verify
from arithmetic_panel import tasks
from mix_last_fit import fit
from slie_cpp.arithmetic_check import grade

ROOT = SOURCE/"math"
TRAIN = 32
NAMES = (("debit","credit"),("mass","rate"),("hours","price"),("volume","units"),
         ("stock","sales"),("base","factor"))


def settings():
    prefix = panel()[0]["prefix"]
    rows,labels = [],[]
    for a,b in NAMES:
        for k in (3,7):
            descriptions = (
                (f"Multiply the sum of {a} and {b} by {k}.",f"({a} + {b}) * {k}"),
                (f"Multiply the difference of {a} minus {b} by {k}.",f"({a} - {b}) * {k}"),
                (f"Add {b} to {k} times {a}.",f"{k} * {a} + {b}"),
                (f"Subtract {k} times {b} from {a}.",f"{a} - {k} * {b}"),
                (f"Increase the product of {a} and {b} by {k}.",f"{a} * {b} + {k}"),
                (f"Decrease the product of {a} and {b} by {k}.",f"{a} * {b} - {k}"),
                (f"Multiply {b} by the sum of {a} and {k}.",f"{b} * ({a} + {k})"),
                (f"Multiply {a} by the difference of {b} minus {k}.",f"{a} * ({b} - {k})"))
            for op,(desc,expr) in enumerate(descriptions):
                text = f"def compute({a}, {b}):\n    # Both inputs are integers. {desc}\n    return"
                rows.append([op,k,a,b,text])
                labels.append(f" {expr}\n")
                check(grade(labels[-1].encode(),op,k,a,b)=="pass","canonical expression")
    check(set(tuple(t[:4]) for t in rows).isdisjoint(tuple(t[:4]) for t in tasks()),"prior arithmetic overlap")
    tokens = fit.encode([prefix+t[-1] for t in rows])
    check(len(set(map(tuple,tokens)))==len(rows)==96,"arithmetic coverage")
    return dict(tasks=rows,prefix=prefix,lengths=list(map(len,tokens))),tokens,labels


def collect(run):
    spec,_,_ = settings()
    models = dict(compact=selected(),source=TIP)
    files = [__file__,r.MODEL,*models.values(),"python/slie_cpp/arithmetic_check.py","experiments/arithmetic_predict.py"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in files},spec=spec,train=TRAIN,
                rule="Use only verified wrong training expressions, never unsupported outputs. Keep 64 held-out cases frozen.")
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
    check(r.read(ROOT/"plan.json")==plan,"arithmetic plan")
    reports = {}
    for name,path in models.items():
        dest = ROOT/f"{name}.json"
        if run:
            save(dest,dict(plan=r.t.digest(ROOT/"plan.json"),bank=generate(path,spec)))
        data = r.read(dest)
        check(data["plan"]==r.t.digest(ROOT/"plan.json"),"arithmetic inputs")
        lines,marks = verify(spec,data["bank"])
        reports[name] = dict(marks=marks,lines=lines,trace=r.t.digest(dest))
        print(name,marks[:TRAIN].count("pass"),marks[TRAIN:].count("pass"),
              [i for i,m in enumerate(marks[:TRAIN]) if m=="wrong"],flush=True)
    if run:
        save(ROOT/"report.json",reports)
    check(r.read(ROOT/"report.json")==reports,"arithmetic audit")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    collect(sys.argv[1]=="run")
