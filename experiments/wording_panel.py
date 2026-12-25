"""Freeze training paraphrases, unseen wording and paired selection before fitting."""
from pathlib import Path
import sys
from compact_continue import examples, settings, selected, score, fit, r, check, save, ROOT as OLD
from compact_math import generate, verify
from compact_transfer import cases
from math_cross import stimuli
from arithmetic_panel import tasks
from slie_cpp.arithmetic_check import grade

ROOT = Path("runs/math-wording-01")
NAMES = (("income","costs"),("total","discount"),("distance","speed"),("height","weight"))
CONSTANTS = (3,7,2,6)


def task(op,k,a,b,style):
    descriptions = (
        (f"Add {b} to {a}. Multiply that result by {k}.",
         f"Take {a} minus {b}. Multiply that result by {k}.",
         f"Start with {a} times {k} and add {b}.",
         f"Start with {a} and take away {b} multiplied by {k}.",
         f"Multiply {a} by {b}, then add {k} to the result.",
         f"Multiply {a} by {b}, then take {k} away from the result.",
         f"First increase {a} by {k}. Then multiply by {b}.",
         f"First reduce {b} by {k}. Then multiply by {a}."),
        (f"Scale the combined value of {a} and {b} by {k}.",
         f"Scale the result of taking {b} away from {a} by {k}.",
         f"Compute {k} copies of {a} added together, plus {b}.",
         f"Take {a} and deduct {k} copies of {b}.",
         f"Compute {a} times {b} plus a fixed offset of {k}.",
         f"Compute {a} times {b} minus a fixed offset of {k}.",
         f"Scale the combined value of {a} and {k} by {b}.",
         f"Scale the result of taking {k} away from {b} by {a}."),
        (f"The output is {k} multiplied by the sum of the inputs.",
         f"The output is {k} multiplied by the first input minus {k} multiplied by the second.",
         f"The output is the second input added to the first input multiplied by {k}.",
         f"The output is the first input minus {k} times the second.",
         f"The output is the product of the inputs plus {k}.",
         f"The output is the product of the inputs minus {k}.",
         f"The output is the second input times the sum of the first input and {k}.",
         f"The output is the first input times the difference between the second input and {k}, in that order."))
    text = f"def compute({a}, {b}):\n    # Both inputs are integers. {descriptions[style][op]}\n    return"
    return [op,k,a,b,text]


def panel():
    old,_,_ = settings()
    original = old["tasks"][:32]
    extra = [task(*t[:4],0) for t in original]
    fresh = [task(op,k,a,b,s) for a,b in NAMES for k in CONSTANTS for op in range(8) for s in (1,2)]
    prior = old["tasks"]+list(cases())+list(stimuli())+list(tasks())
    check(len({tuple(t[:4]) for t in fresh})==128 and
          {tuple(t[:4]) for t in fresh}.isdisjoint(tuple(t[:4]) for t in prior),"held-out overlap")
    texts = {t[-1] for t in extra+fresh}
    check(len(texts)==288 and texts.isdisjoint(t[-1] for t in prior),"wording overlap")
    rows = original+extra+fresh
    prompts = fit.encode([old["prefix"]+t[-1] for t in rows])
    check(len(set(map(tuple,prompts)))==len(rows)==320,"token overlap")
    return dict(tasks=rows,prefix=old["prefix"],lengths=list(map(len,prompts))),prompts


def collect(run):
    spec,prompts = panel()
    model = selected()
    paths = [__file__,model,r.MODEL,OLD/"plan.json",OLD/"compact.json",OLD/"before.tsv",
             "python/slie_cpp/arithmetic_check.py","experiments/arithmetic_predict.py"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in paths},spec=spec,
        rule="Original 22 failed teacher decisions plus all common wrong decisions on paired verified failures. "
             "Repeat original vs use paraphrase. Same parent, seed, guards, targets and steps. "
             "Report both wordings and per-case losses on 256 fresh prompts. No selection.")
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
        save(ROOT/"parent.json",dict(bank=generate(model,spec),plan=r.t.digest(ROOT/"plan.json")))
    check(r.read(ROOT/"plan.json")==plan,"panel plan")
    saved = r.read(ROOT/"parent.json")
    check(saved["plan"]==r.t.digest(ROOT/"plan.json"),"panel inputs")
    bank = saved["bank"]
    old,_,_,wrong,answers,rows = examples()
    _,_,settings_labels = settings()
    check(bank[:32]==old,"training reproduction")
    train = dict(tasks=spec["tasks"][:64],lengths=spec["lengths"][:64])
    _,marks = verify(train,bank[:64])
    before,_ = score(False,OLD/"before.tsv",dict(parent=model),rows)
    alt,positions = [],[]
    for i,answer in zip(wrong,answers,strict=True):
        p = prompts[32+i]
        check(grade(settings_labels[i].encode(),*spec["tasks"][32+i][:4])=="pass","label")
        for j,t in enumerate(answer):
            positions.append([i,j])
            alt.append([len(p),*p,*answer[:j+1],int(t==0)])
    other,_ = score(run,ROOT/"alternate.tsv",dict(parent=model),alt)
    shared = [pair for pair,a,b in zip(positions,before["parent"],other["parent"],strict=True)
              if not a and not b and marks[32+pair[0]]=="wrong"]
    check(0<len(shared)<=42,"target budget")
    result = dict(shared=shared,marks=marks,trace=r.t.digest(ROOT/"parent.json"),scores=r.t.digest(ROOT/"alternate.tsv"))
    if run:
        save(ROOT/"common.json",result)
    check(r.read(ROOT/"common.json")==result,"verified set")
    print(shared,marks[:32].count("pass"),marks[32:].count("pass"))


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    collect(sys.argv[1]=="run")
