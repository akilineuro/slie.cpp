"""Use the existing 0.1-logit threshold and a grid of 2.5% increments."""
import subprocess
import sys
from mix_last_fit import ROOT, selected_parent, FULL, build, validate, r, save, check, identity
from second_scale import score, verify, CLI
from plain_last_scale import first, GRID, FLOOR
from second_scale_bench import TOOL
from plain_scale_eval import target_row


def select(run):
    plan,_,rows = build()
    validate(plan)
    target_row(rows)
    target, = [v for _,_,t,v in rows if t]
    files = [__file__,ROOT/"fit.json",ROOT/"plan.json",selected_parent(),FULL,CLI,TOOL,
             "experiments/second_scale.py","experiments/plain_last_scale.py"]
    spec = dict(inputs={str(p):r.t.digest(p) for p in files},grid=list(GRID),floor=FLOOR)
    if run:
        save(ROOT/"grid.json",spec)
    check(spec==r.read(ROOT/"grid.json"),"grid inputs")
    scores = {}
    for offset in range(0,len(GRID),4):
        amounts = GRID[offset:offset+4]
        folder = ROOT/f"grid-{offset}"
        if run:
            values = ",".join(str(n) for n in amounts if n<1000)
            subprocess.run([TOOL,r.MODEL,FULL,folder,"--grid",values,"--parent",selected_parent()],
                           check=True,timeout=60,stdout=subprocess.PIPE)
        models = {n:folder/f"{n}.slie" if n<1000 else FULL for n in amounts}
        for n,path in models.items():
            if n<1000:
                verify(selected_parent(),FULL,path,n,dict(parent_id=identity(selected_parent()),source_id=identity(FULL),
                       adapter_id=identity(path),strength=str(n),recipe_id=path.read_bytes()[56:88].hex()))
        _,margins = score(run,ROOT/f"grid-{offset}.tsv",models,[target])
        for n,path in models.items():
            scores[n] = margins[n][0]
            if first(scores) is not None:
                result = dict(strength=n,margin=scores[n],digest=r.t.digest(path),
                              scores={str(k):v for k,v in scores.items()})
                if run:
                    save(ROOT/"selection.json",result)
                check(r.read(ROOT/"selection.json")==result,"search disagreement")
                return path,result,rows
    raise ValueError("no qualifying strength")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(select(sys.argv[1]=="run")[1])
