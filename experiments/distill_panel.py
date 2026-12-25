"""Freeze fresh training and transfer prompts before observing retry outcomes."""
from pathlib import Path
import os
import sys
from transfer_retry import ROOT as PREV, SOURCE, frozen, models, fit, old, r, check, save, generate
from full_scope import TOOL

ROOT = Path("runs/distill-01")
GROUPS = ("train","test")
NAMES = {
    "train":[("elm","pine"),("books","folders"),("rent_due","tax_due"),("kg_in","kg_out")],
    "test":[("lime","cedar"),("bags","crates"),("lab_fee","exam_fee"),("days_on","days_off")]
}


def panel(group,prefix):
    direct,restated = [],[]
    for a,b in NAMES[group]:
        for k in (3,7,5,8):
            for op,x,sign,y in ((0,b,"plus",a),(1,a,"minus",b)):
                for single in (False,True):
                    text = f"Return {x} {sign} {y}. " + (f"Multiply {y} by {k} before combining them."
                             if single else f"Multiply the result by {k} after combining them.")
                    if group=="test":
                        text = f"Compute {x} {sign} {y}. " + (f"Scale only {y} by {k} first."
                                if single else f"Scale the final result by {k}.")
                    if single:
                        alt = f"First multiply {y} by {k}. " + (f"Add this product to {x}." if op==0
                                                                else f"Subtract this product from {x}.")
                    else:
                        alt = (f"Add {y} to {x}." if op==0 else f"Subtract {y} from {x}.")
                        alt += f" Then multiply the answer by {k}."
                    for rows,description in ((direct,text),(restated,alt)):
                        prompt = f'def calculate({a}: int, {b}: int) -> int:\n    """{description}"""\n    return'
                        rows.append([op+2*int(single),k,a,b,prompt])
    return {label:dict(prefix=prefix,tasks=rows,lengths=list(map(len,fit.encode([prefix+t[-1] for t in rows]))))
            for label,rows in (("direct",direct),("restated",restated))}


def plan():
    previous = frozen()
    _,_,_,history = old.prior.plan()
    seen = previous["main"]["tasks"]+history["tasks"]+list(old.prior.tasks())
    for folder in (old.OLD,old.ROOT,SOURCE):
        seen += r.read(folder/"plan.json")["spec"]["tasks"]
    specs = {g:panel(g,previous["main"]["prefix"]) for g in GROUPS}
    new = [t for g in GROUPS for t in specs[g]["direct"]["tasks"]]
    keys = {tuple(t[:4]) for t in new}
    check(len(keys)==128 and keys.isdisjoint(tuple(t[:4]) for t in seen),"overlap")
    files = [__file__,TOOL,r.MODEL,models()["parent"],PREV/"plan.json",PREV/"report.json",SOURCE/"report.json",
             os.environ["SLIE_LIBRARY"],"experiments/audit_transfer_retry.py","python/slie_cpp/arithmetic_check.py",
             "python/slie_cpp/formula_checks.py","experiments/compact_continue.py"]
    return dict(inputs={str(p):r.t.digest(p) for p in files},specs=specs,seeds=["101","202"],
                method="On training only, learn the first token difference of a wrong direct answer and a verified parent restatement. Protect the earliest tokens of passing direct answers round-robin up to 65 positions, plus prior replay.",
                rule="Each seed must repair a training failure and improve direct test answers with at least one common new complete test pair. No lost pass across all panels or changed cache control. Compare to verified restatement separately.")


def specs():
    manifest = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==d for p,d in manifest["inputs"].items()),"inputs")
    return manifest["specs"]


def baseline(g,run):
    both = specs()[g]
    out = {}
    for label,panel_spec in both.items():
        path = ROOT/(g+"-"+label+".json")
        if run:
            check(not path.exists(),"existing baseline")
            save(path,dict(plan=r.t.digest(ROOT/"plan.json"),bank=generate(models()["parent"],panel_spec)))
        data = r.read(path)
        check(data["plan"]==r.t.digest(ROOT/"plan.json") and len(data["bank"])==64,"baseline")
        out[label] = data["bank"]
    return out


if __name__=="__main__":
    mode, = sys.argv[1:]
    if mode=="freeze":
        manifest = plan()
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",manifest)
    elif mode in GROUPS:
        baseline(mode,True)
    else:
        check(mode=="audit" and plan()==r.read(ROOT/"plan.json"),"plan")
