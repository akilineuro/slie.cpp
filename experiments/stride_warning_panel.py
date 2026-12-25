"""Prospective warning trial. Collect only the parent and five-percent generations."""
import json
from pathlib import Path
import sys

from plain_last_scale import PARENT, FULL, artifact, select, r, check
from plain_risk import EARLY, fit
from stride_risk import ordinal, generate, panel
from stride_batch_grade import grade

ROOT = Path("runs/stride-warning-01")
LOW = artifact(50)
NAMES = (("tickets","limit"),("prices","units"),("shapes","length"),("records","volume"))


def tasks(indexed):
    for left,right in NAMES:
        for s in range(2,10):
            for mode,verb in (("head","Keep"),("drop","Remove")):
                suffix = {2:"nd",3:"rd"}.get(s,"th")
                wording = (f"Select indices 0, {s}, {2*s}, {3*s}, ... from the result." if indexed else
                           f"From the result, take every {s}{suffix} item starting at index 0.")
                prompt = (f"def choose_samples({left}, {right}):\n"
                          f"    # {verb} the first {right} items of {left}. {wording}\n"
                          f"    # Use Python slicing with 0 <= {right} <= len({left}).\n    return")
                yield [mode,s,left,right,prompt]


def cohort(verdicts,lines):
    parent,low = verdicts["parent"],verdicts["low"]
    check(len(parent)==len(low)==len(lines["parent"])==len(lines["low"])>0,"coverage")
    return [i for i,v in enumerate(parent) if v=="pass" and low[i]=="pass"
            and lines["parent"][i]==lines["low"][i]]


def collect(run):
    check(select(False)["selected"]==50,"frozen strength")
    base = panel()
    a,b = list(tasks(True)),list(tasks(False))
    for group in (a,b):
        ordinal.disjoint(group,base["tasks"]+r.read(EARLY/"plan.json")["spec"]["tasks"])
    prompts = fit.encode([base["prefix"]+t[-1] for t in a+b])
    spec = dict(tasks=a+b,prefix=base["prefix"],lengths=list(map(len,prompts)))
    paths = [__file__,r.MODEL,r.BUILD/"slie",PARENT,LOW,FULL,"experiments/stride_batch_grade.py"]
    plan = dict(spec=spec,inputs={str(p):r.t.digest(p) for p in paths},strength=50,
                rule="any token with parent margin + 20*(low margin - parent margin) <= 0",
                control="equal number of smallest parent minimum margins, ties by ascending ID",
                outcome="previously passing line loses primary pass at full strength")
    if run:
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
    check(plan==r.read(ROOT/"plan.json"),"trial manifest")
    banks = {}
    for name,path in (("parent",PARENT),("low",LOW)):
        dest = ROOT/f"{name}.json"
        if run:
            with dest.open("x") as f:
                json.dump(dict(adapter=r.t.digest(path),bank=generate(path,spec)),f)
        saved = r.read(dest)
        check(saved["adapter"]==r.t.digest(path),"identity")
        banks[name] = saved["bank"]
    verdicts,_,lines = grade(spec,banks)
    eligible = cohort(verdicts,lines)
    ids = [i for i in eligible if [t[0] for t in banks["parent"][i]]==[t[0] for t in banks["low"][i]]]
    check(ids,"no common token paths")
    result = dict(ids=ids,excluded=sorted(set(eligible)-set(ids)),code=r.t.digest(__file__),parent=verdicts["parent"].count("pass"),low=verdicts["low"].count("pass"))
    if run:
        with (ROOT/"cohort.json").open("x") as f:
            json.dump(result,f)
    check(r.read(ROOT/"cohort.json")==result,"eligibility")
    return spec,prompts,banks,ids


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(collect(sys.argv[1]=="run")[-1])
