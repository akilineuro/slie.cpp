"""Factorial comparison on four new name pairs. No outcomes feed selection."""
import os
import sys
from math_strength import ROOT, SOURCE, CHILD, selected, artifact, check, save, r
from compact_math import settings, fit, verify, generate
from compact_transfer import cases
from arithmetic_panel import tasks

NAMES = (("length","depth"),("stockpile","orders"),("wage","bonus"),("supply","demand"))
COEFFICIENTS = (3,7,4,8)


def stimuli():
    # Keep the function name, prefix and comment preamble identical in both versions.
    for a,b in NAMES:
        for k in COEFFICIENTS:
            for op,(direct,reworded) in enumerate((
                (f"Multiply the sum of {a} and {b} by {k}.",f"Return the sum of {a} and {b}, scaled by {k}."),
                (f"Multiply the difference of {a} minus {b} by {k}.",f"Return {k} times the result of subtracting {b} from {a}."),
                (f"Add {b} to {k} times {a}.",f"Return {b} plus the product of {a} and {k}."),
                (f"Subtract {k} times {b} from {a}.",f"Return {a} minus the product of {b} and {k}."),
                (f"Increase the product of {a} and {b} by {k}.",f"Return {k} more than {a} times {b}."),
                (f"Decrease the product of {a} and {b} by {k}.",f"Return {k} less than {a} times {b}."),
                (f"Multiply {b} by the sum of {a} and {k}.",f"Return the product of {b} and the sum of {k} and {a}."),
                (f"Multiply {a} by the difference of {b} minus {k}.",f"Return the product of {a} and the result of subtracting {k} from {b}."))):
                for text in (direct,reworded):
                    yield [op,k,a,b,f"def compute({a}, {b}):\n    # Both inputs are integers. {text}\n    return"]


def frozen():
    result = r.read(ROOT/"selection.json")
    path = artifact(result["chosen"])
    check(result["chosen"]<1000 and r.t.digest(path)==result["digest"] and all(
        r.t.digest(ROOT/k)==v for k,v in result["files"].items()),"frozen alternative")
    return path


def panel():
    original,_,_ = settings()
    prior = original["tasks"]+list(cases())+list(tasks())
    rows = list(stimuli())
    check(len(rows)==256 and all(rows[j][:4]==rows[j+1][:4] for j in range(0,256,2)),"pair layout")
    keys = {tuple(t[:4]) for t in rows}
    check(len(keys)==128 and keys.isdisjoint(tuple(t[:4]) for t in prior),"old cases")
    tokens = fit.encode([original["prefix"]+t[-1] for t in rows])
    check(len(set(map(tuple,tokens)))==len(rows),"duplicate tokens")
    return dict(prefix=original["prefix"],tasks=rows,lengths=list(map(len,tokens)))


def collect(run):
    spec = panel()
    models = dict(parent=selected(),full=CHILD,scaled=frozen())
    paths = [__file__,ROOT/"selection.json",*models.values(),r.MODEL,r.BUILD/"slie",os.environ["SLIE_LIBRARY"],
             "experiments/arithmetic_predict.py","python/slie_cpp/arithmetic_check.py"]
    plan = dict(spec=spec,inputs={str(p):r.t.digest(p) for p in paths},
                rule="Compare every model to parent by wording and training versus novel coefficients. No selection.")
    dest = ROOT/"cross-plan.json"
    if run:
        save(dest,plan)
    check(r.read(dest)==plan,"cross inputs")
    reports = {}
    for name,model in models.items():
        path = ROOT/f"cross-{name}.json"
        if run:
            save(path,dict(plan=r.t.digest(dest),bank=generate(model,spec)))
        saved = r.read(path)
        check(saved["plan"]==r.t.digest(dest),"cross trace")
        lines,marks = verify(spec,saved["bank"])
        reports[name] = dict(trace=r.t.digest(path),marks=marks)
        print(name,marks.count("pass"),flush=True)
    if run:
        save(ROOT/"cross.json",reports)
    check(r.read(ROOT/"cross.json")==reports,"cross verifier")
    return spec,reports


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    collect(sys.argv[1]=="run")
