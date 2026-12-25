"""Independent reference for the complete three-decision update panel."""
from pathlib import Path
import os
import sys
from stride_margin import PARENT, FULL, identity, r, check
from count_replay_eval import grade
from priority_time import save

ROOT = Path("runs/trace-wide-01")


def source():
    a,b = (p.parent/"answers.json" for p in (PARENT,FULL))
    base,trial = map(r.read,(a,b))
    spec = trial["manifest"]["spec"]
    check(spec==base["manifest"]["panel"] and len(spec["tasks"])==144,"panel lineage")
    check(FULL.read_bytes()[88:120].hex()==identity(PARENT) and
          identity(FULL)==r.read(FULL.parent/"fit.json")["info"]["adapter_id"],"adapter lineage")
    check(all(trial["manifest"]["inputs"][str(p)]==r.t.digest(p) for p in (PARENT,FULL,a)),
          "manifest")
    paths = [__file__,a,b,PARENT,FULL,r.MODEL,r.BUILD/"slie",os.environ["SLIE_LIBRARY"],
             "experiments/count_replay_eval.py","experiments/stride_batch_grade.py",
             "python/slie_cpp/retention.py"]
    return spec,dict(parent=base["bank"],full=trial["bank"]),{str(p):r.t.digest(p) for p in paths}


def reference(run):
    spec,banks,inputs = source()
    marks,extra,lines = grade(spec,banks)
    result = dict(inputs=inputs,marks=marks,extra=extra,
                  lines={k:[v.hex() for v in row] for k,row in lines.items()})
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"reference.json",result)
    check(result==r.read(ROOT/"reference.json"),"reference mismatch")
    print({k:v.count("pass") for k,v in marks.items()},extra)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    reference(sys.argv[1]=="run")
