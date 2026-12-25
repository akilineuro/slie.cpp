"""Repeat the highest deadline count for three full cycles, against prior 16/16."""
import json
from pathlib import Path
import sys

import stride_width as sweep
from stride_goodput import assess,quality,reference
from stride_width import GRID,BASE,trial,check,r

SCREEN = Path("runs/stride-width-01")


def choose(rows):
    check(len(rows)==len(GRID) and [(row["width"],row["cap"]) for row in rows]==list(GRID),
          "incomplete screen")
    best = max(rows,key=lambda row:(row["total"]["timely"],row["total"]["completed"]))
    return best["width"],best["cap"]


def baseline():
    out = BASE/"fit"
    row = sweep.audit.audit(out,True)
    start = r.read(out/"result.json")["start"]
    with (out/"rows").open() as stream:
        extra = quality(map(json.loads,stream),start,list(trial.arrivals()),*reference())
    return dict(width=16,cap=16,**row,**extra)


def compare(a,b):
    return dict(timely=b["total"]["timely"]-a["total"]["timely"],
                correct_timely=b["correct_timely"]-a["correct_timely"],
                completed=b["total"]["completed"]-a["total"]["completed"],
                correct=b["correct"]-a["correct"])


if __name__=="__main__":
    mode,root = sys.argv[1],Path(sys.argv[2])
    if len(sys.argv)==4:
        # Worker only. The parent verifies the winning profile before launch.
        order = r.read(root/"plan.json")["profiles"]
        sweep.run(root,order,3)
    else:
        selected = choose(assess(SCREEN,GRID,1))
        if mode=="run":
            print("selected",selected,flush=True)
            sweep.run(root,[selected],3)
        elif mode=="audit":
            a = baseline()
            b, = assess(root,[selected],3)
            print(json.dumps(dict(previous=a,repeat=b,delta=compare(a,b))))
        else:
            raise ValueError("use run or audit")
