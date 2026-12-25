"""Frozen, paired comparison of interval counting strategies on synthetic Python tasks."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_strength_holdout import q,r,check,save
from slie_cpp import formula_checks as fc

# Meaning of the endpoints is varied within each group without changing identifiers.
DOMAINS = (
    ("pages","first","last","page","book",1),
    ("seats","low","high","seat","theater",1),
    ("frames","begin","end","frame","video",1),
    ("days","start","finish","day","schedule",1),
    ("tickets","lo","hi","ticket","raffle",3),
    ("tiles","left","right","tile","row",4),
    ("boxes","lower","upper","box","warehouse",5),
    ("slots","a","b","slot","rack",6),
)
BOUNDS=((True,True),(True,False),(False,True),(False,False))
PREFIX={
    "direct":"",
    "neutral":"# Work carefully with the integer inputs. Use one arithmetic expression.\n"
              "# Check your result for small inputs before returning it.\n",
    "rule":"# To count integers, subtract the lower bound from the upper bound.\n"
           "# Add one if both ends count, subtract one if neither counts.\n"
           "# With one end included the difference already gives the count.\n",
    "examples":'''def closed(x, y):
    """Count integers from x to y including both ends."""
    return y - x + 1

def half_open(x, y):
    """Count integers from x through y excluding only y."""
    return y - x

def interior(x, y):
    """Count integers strictly between x and y."""
    return y - x - 1

''',
}
ARMS=(*PREFIX,"reversed")


def tasks():
    rows=[]
    for i,(key,x,y,unit,place,scale) in enumerate(DOMAINS):
        for j,(left,right) in enumerate(BOUNDS):
            clause=(f"{'Include' if left else 'Exclude'} {x} and {'include' if right else 'exclude'} {y}."
                    if i%2==0 else
                    ("Count both endpoints.","Omit only the upper endpoint.",
                     "Omit only the lower endpoint.","Omit both endpoints.")[j])
            request=("Return the number selected." if scale==1 else
                     f"Each selected {unit} costs {scale} credits. Return total cost.")
            desc=(f"In this {place}, select all consecutive {unit} numbers from {x} to {y} "
                  f"({x} < {y}). {clause} {request}")
            rows.append(((left,right,scale),key,x,y,desc))
    return rows


TASKS=tasks()


def prefix(arm):
    if arm=="reversed":
        return "\n\n".join(reversed(PREFIX["examples"].strip().split("\n\n")))+"\n\n"
    return PREFIX[arm]


def sites(t):
    (left,right,scale),_,x,y,_=t
    def count(a,b):
        return scale*sum(1 for i in range(a,b+1) if (i>a or left) and (i<b or right))
    grid=[(a,b,count(a,b)) for a in range(-5,0) for b in range(5)]
    probes=[(a,b,scale*(b-a-1+left+right)) for a in range(7,10) for b in range(12,15-(a-7))]
    check(fc.corroborated_grid(grid,probes),"inconsistent specification")
    return grid,probes


def verdict(t,row):
    return fc.grid_verdict(t[2],t[3],sites(t)[0],bytes.fromhex(row["raw"]))


def summarize(bank):
    answers={q.prompt(t):verdict(t,bank[q.prompt(t)]) for t in TASKS}
    passed={p for p,v in answers.items() if v=="pass"}
    complete={d[0] for d in DOMAINS if all(q.prompt(t) in passed for t in TASKS if t[1]==d[0])}
    return passed,complete,dict(Counter(answers.values()))


def run(mode,build,model,lib,out):
    check(mode in ("run","audit"),"mode")
    check(len(set(map(q.prompt,TASKS)))==len(TASKS)==32,"duplicate prompt")
    design=dict(driver=r.digest(__file__),model=r.digest(model),library=r.digest(lib),
                checker=r.digest(fc.__file__),trace=r.digest(q.__file__),tasks=TASKS,
                prefixes={a:prefix(a) for a in ARMS},selections=False,
                gate="each lesson must gain a complete plain and scaled group over direct and neutral with no individual losses")
    for t in TASKS:
        sites(t)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save(out,"plan",design)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"library mismatch")
            for arm in ARMS:
                pair=r.replay(e,0,TASKS,lambda t:prefix(arm)+q.prompt(t))
                save(out,arm,pair)
                print(arm,summarize(pair[0])[1:],flush=True)
    check(r.read(out,"plan")==json.loads(json.dumps(design)),"changed inputs")
    banks=[]
    summary={}
    for arm in ARMS:
        pair=r.read(out,arm)
        r.validate(pair,TASKS)
        banks.extend(pair)
        summary[arm]=summarize(pair[0])
    print("verified records",r.audit_answers(build/"slie",model,banks))
    for arm,(wins,groups,counts) in summary.items():
        print(arm,counts,sorted(groups))
        if arm in ("direct","neutral"):
            continue
        for control in ("direct","neutral"):
            old,oldgroups,_=summary[control]
            gains=groups-oldgroups
            gate=not old-wins and all(any(d[0] in gains and (d[-1]>1)==scaled for d in DOMAINS)
                                      for scaled in (False,True))
            print(control,"gained",len(wins-old),"lost",len(old-wins),"gate",gate)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
