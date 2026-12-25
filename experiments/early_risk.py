"""Measure damage from the first paired update on independent synthetic prompts."""
import json
from pathlib import Path
import sys

from stride_risk import indexed, ordinal, losses, generate, grade, panel
from pair_gap_fit import ROOT as SOURCE, PARENT, fit, r, check

ROOT = Path("runs/early-risk-01")
FULL = SOURCE/"child.slie"


def collect(run):
    base = panel()
    a,b = list(indexed()),list(ordinal.tasks())
    for bank in (a,b):
        ordinal.disjoint(bank,base["tasks"])
    check(len(a)==len(b)==64 and all(x[:4]==y[:4] and x[-1]!=y[-1] for x,y in zip(a,b)),"pairing")
    prompts = fit.encode([base["prefix"]+t[-1] for t in a+b])
    spec = dict(prefix=base["prefix"],tasks=a+b,lengths=list(map(len,prompts)))
    paths = [__file__,PARENT,FULL,r.MODEL,r.BUILD/"slie",SOURCE/"fit.json","experiments/stride_risk.py"]
    manifest = dict(spec=spec,inputs={str(p):r.t.digest(p) for p in paths})
    check(FULL.read_bytes()[88:120]==PARENT.read_bytes()[-32:] and
          FULL.read_bytes()[-32:].hex()==r.read(SOURCE/"fit.json")["info"]["adapter_id"],"lineage")
    if run:
        ROOT.mkdir(mode=0o700)
        with (ROOT/"plan.json").open("x") as f:
            json.dump(manifest,f)
    check(r.read(ROOT/"plan.json")==manifest,"probe inputs")
    banks = {}
    for name,path in (("parent",PARENT),("full",FULL)):
        dest = ROOT/f"{name}.json"
        if run:
            with dest.open("x") as f:
                json.dump(dict(adapter=r.t.digest(path),bank=generate(path,spec)),f)
        saved = r.read(dest)
        check(saved["adapter"]==r.t.digest(path),"identity")
        banks[name] = saved["bank"]
    grades,_,lines = grade(spec,banks)
    result = losses(grades,lines)
    if run:
        with (ROOT/"risk.json").open("x") as f:
            json.dump(result,f)
    check(r.read(ROOT/"risk.json")==result,"verdicts")
    return result,spec,banks,prompts


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(collect(sys.argv[1]=="run")[0])
