"""Screen appended strengths only at the observed failure positions."""
import csv
import json
from pathlib import Path
import subprocess

from token_gaps import ROOT,CLI,PATHS,prepare,r,check
from audit_token_gaps import parse
from check_delta_down import verify

SCALE = Path("build-delta-down/slie-scale-down")
STEPS = (100,200,250,300,400,500)


def run():
    plan,body = prepare()
    check(plan==r.read(ROOT/"plan.json"),"inputs")
    folder = ROOT/"strength"
    folder.mkdir(mode=0o700,exist_ok=False)
    parent,child = PATHS["full"],PATHS["child"]
    paths = {0:parent,1000:child}
    for amount in STEPS:
        dest = folder/f"{amount}.slie"
        output = subprocess.check_output([SCALE,r.MODEL,child,dest,str(amount),"--parent",parent],
                                         text=True,timeout=60)
        verify(parent,child,dest,amount,dict(x.split("\t") for x in output.splitlines()))
        paths[amount] = dest
    names = {p.read_bytes()[-32:].hex():n for n,p in paths.items()}
    check(len(names)==len(paths),"adapter IDs")
    names["base"] = "base"
    results = []
    for fmt in ("fp32","int8","int4"):
        subset = [(i,c) for i,c in enumerate(plan["cases"]) if c["fmt"]==fmt]
        rows = b"".join(body.splitlines(keepends=True)[i] for i,c in subset)
        raw = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal",fmt,"2048",*paths.values()],
                                      input=rows,timeout=180)
        (folder/f"{fmt}.tsv").write_bytes(raw)
        scores = parse(csv.DictReader(raw.decode().splitlines(),delimiter="\t"),[c for i,c in subset],names)
        for j,(i,c) in enumerate(subset):
            check(scores[j,0]["predicted"]==c["full"] and scores[j,1000]["predicted"]==c["child"],"anchors")
            results.append(dict(case=c,margins={k:scores[j,k]["margin"] for k in paths},
                                wins=[k for k in sorted(paths) if scores[j,k]["rank"]==1]))
    (folder/"results.json").write_text(json.dumps(results))
    for k in sorted(paths):
        print(k,"corrected",[d["case"]["i"] for d in results if d["case"]["role"]=="repair" and k in d["wins"]],
              "lost",[d["case"]["i"] for d in results if d["case"]["role"]=="loss" and k not in d["wins"]])


if __name__=="__main__":
    run()
