"""Collect verified stride decisions on independent synthetic inputs."""
from pathlib import Path
import sys
from first_scale_collect import settings, generate, artifact, check, fit, save, r
from stride_replay_bank import disjoint
from stride_batch_grade import grade
from count_replay_eval import grade as reference

ROOT = Path("runs/balanced-replay-01")
NAMES = (("apples","count"),("birds","num"),("colors","length"),("digits","limit"),
         ("folders","amount"),("grades","size"),("images","total"),("jobs","n"),
         ("keys","k"),("lines","qty"),("messages","take"),("notes","number"))


def tasks(indexed):
    for x,y in NAMES:
        for s in range(2,10):
            for mode,verb in (("head","Keep"),("drop","Remove")):
                suffix = {2:"nd",3:"rd"}.get(s,"th")
                wording = (f"Select indices 0, {s}, {2*s}, {3*s}, ... from the result." if indexed else
                           f"From the result, take every {s}{suffix} item starting at index 0.")
                prompt = (f"def sample_series({x}, {y}):\n"
                          f"    # {verb} the first {y} items of {x}. {wording}\n"
                          f"    # Use Python slicing with 0 <= {y} <= len({x}).\n    return")
                yield [mode,s,x,y,prompt]


def collect(run):
    original,n,_ = settings()
    previous = original["tasks"]+r.read(Path("runs/stride-warning-01/plan.json"))["spec"]["tasks"]
    previous += r.read(Path("runs/priority-time-01/plan.json"))["spec"]["tasks"]
    a,b = list(tasks(True)),list(tasks(False))
    for group in (a,b):
        disjoint(group,previous)
    prompts = fit.encode([original["prefix"]+row[-1] for row in a+b])
    check(len({tuple(p) for p in prompts})==len(a+b)==384,"unique inputs")
    spec = dict(prefix=original["prefix"],tasks=a+b,lengths=list(map(len,prompts)))
    model = artifact(n)
    files = [__file__,model,r.MODEL,r.BUILD/"slie","experiments/stride_batch_grade.py","experiments/count_replay_eval.py"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in files},spec=spec,
                selection="Primary passes with a standalone final stride digit after colon. "
                "Order by SHA256 of balanced-01/ followed by decimal case ID. "
                "Select first per represented (mode,stride,notation) vs same number first overall.")
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
        save(ROOT/"parent.json",dict(bank=generate(model,spec),adapter=r.t.digest(model)))
    check(plan==r.read(ROOT/"plan.json"),"bank inputs")
    data = r.read(ROOT/"parent.json")
    check(data["adapter"]==r.t.digest(model),"parent")
    bank = data["bank"]
    marks,_,lines = (grade if run else reference)(spec,dict(parent=bank))
    eligible = {}
    for i,(row,task,mark,line) in enumerate(zip(bank,a+b,marks["parent"],lines["parent"],strict=True)):
        if mark!="pass":
            continue
        digit = str(task[1]).encode()
        matches = [j for j,t in enumerate(row) if bytes.fromhex(t[1])==digit
                   and b"".join(bytes.fromhex(u[1]) for u in row[:j]).endswith(b":")
                   and line.endswith(b":"+digit+b"]\n")]
        if len(matches)==1:
            eligible[i] = (matches[0],(task[0],task[1],"indices" if i<len(a) else "ordinal"))
    print("passes",marks["parent"].count("pass"),"eligible",len(eligible),
          "groups",len(set(g for _,g in eligible.values())),flush=True)
    return prompts,bank,eligible,model


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    collect(sys.argv[1]=="run")
