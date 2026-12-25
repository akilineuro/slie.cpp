"""Freeze balanced multiplication scope contrasts before training."""
import os
from pathlib import Path
import sys
import reachable_eval as prior
from reachable_fit import previous, check, save, fit, r
from slie_cpp.arithmetic_check import grade

ROOT = Path("runs/scope-01")
TOOL = Path("build-columns/slie-fit-down")
ARMS = ("plain","paired")
TRAIN = 16


def pairs():
    for train,names,constants in (
        (True,(("debit","credit"),("mass","rate")),(3,7)),
        (False,(("freight","duty"),("width_cm","height_cm"),("stock_in","stock_out"),("income_a","income_b")),(3,7,4,9))):
        for a,b in names:
            for k in constants:
                for plus in (True,False):
                    left,right,sign = (b,a,"+") if plus else (a,b,"-")
                    for both in (True,False):
                        op = (0 if plus else 1)+(0 if both else 2)
                        if train:
                            what = f"both terms by {k}" if both else f"only {right} by {k}"
                            text = f"Compute {left} {sign} {right}, multiplying {what}."
                        else:
                            what = "the entire expression" if both else "the second term only"
                            text = f"In {left} {sign} {right}, apply a factor of {k} to {what}."
                        template = f"def compute({a}, {b}):\n    # Both inputs are integers. {text}\n    return"
                        stem = f" ({left} {sign} {right}"
                        end = f") * {k}\n" if both else f" * {k})\n"
                        yield [op,k,a,b,template],stem,end


def freeze(run):
    _,_,old,_ = prior.plan()
    prefix = old["prefix"]
    items = list(pairs())
    tasks,stems,ends = [list(v) for v in zip(*items,strict=True)]
    seen = old["tasks"]+list(prior.tasks())
    check(len(tasks)==80 and len({t[-1] for t in tasks})==80 and
          {t[-1] for t in tasks}.isdisjoint(t[-1] for t in seen),"wording overlap")
    check({tuple(t[:4]) for t in tasks[TRAIN:]}.isdisjoint(tuple(t[:4]) for t in seen+tasks[:TRAIN]),"task overlap")
    for i,(task,stem,end) in enumerate(items):
        other = items[i^1]
        check(task[1:4]==other[0][1:4] and task[0]^2==other[0][0] and stem==other[1],"pair")
        check(grade((stem+end).encode(),*task[:4])=="pass" and
              grade((stem+other[2]).encode(),*task[:4])=="wrong","ambiguous pair")
    raw = [prefix+t[-1] for t in tasks]
    prompts = fit.encode(raw)
    partial = fit.encode([x+y for x,y in zip(raw,stems,strict=True)])
    full = fit.encode([x+y+z for x,y,z in zip(raw,stems,ends,strict=True)])
    guided = [[*t[:4],t[-1]+stem] for t,stem,_ in items]
    spec = dict(prefix=prefix,tasks=tasks+guided,lengths=list(map(len,prompts+partial)))
    rows = []
    for i,(p,s,f) in enumerate(zip(prompts,partial,full,strict=True)):
        check(p==s[:len(p)] and s==f[:len(s)] and len(p)<len(s)<len(f),"token boundary")
        check(s[len(p):]==partial[i^1][len(prompts[i^1]):],"stem mismatch")
        rows.append([len(p),*f[:len(s)+1],full[i^1][len(partial[i^1])]])
    check(len({v[-2] for v in rows[::2]})==len({v[-2] for v in rows[1::2]})==1
          and all(v[-2]!=v[-1] for v in rows),"unmatched targets")
    files = [__file__,r.MODEL,previous.selected(),TOOL,os.environ["SLIE_LIBRARY"],
             prior.ROOT/"plan.json",prior.ROOT/"report.json","python/slie_cpp/arithmetic_check.py"]
    manifest = dict(spec=spec,stems=stems,inputs={str(p):r.t.digest(p) for p in files},
                    rule="Only the first 16 pairs of free and guided prompts supply training decisions. Require new free and guided pair gains, no lost passes on any panel or changed controls.",arms=list(ARMS))
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",manifest)
    check(manifest==r.read(ROOT/"plan.json"),"manifest")
    return rows


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    rows = freeze(sys.argv[1]=="run")
    print(len(rows),[(v[0],len(v)-3,*v[-2:]) for v in rows[:4]])
