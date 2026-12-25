"""Development-only strength selection on the 64 prior live prompts."""
from pathlib import Path
import json
import os
import subprocess
import sys

from opening_transfer import PATHS,ORIGINAL,r,transfer,check,fit
from check_delta_down import verify

TOOL = Path("build-delta-down/slie-scale-down")
GRID = (125,250,500,750)
SOURCE = Path("runs/opening-transfer-01")


def plan():
    spec = r.read(SOURCE/"plan.json")
    check(all(r.t.digest(k)==v for k,v in spec["trial"].items()),"opening drift")
    check(r.read(fit.ROOT/"plan.json")["inputs"][os.environ["SLIE_LIBRARY"]]==r.t.digest(os.environ["SLIE_LIBRARY"]),"build")
    files = [TOOL,__file__,SOURCE/"plan.json",r.MODEL,*PATHS.values(),
             *(ORIGINAL/"contrast"/f"{fmt}-transfer.json" for fmt in spec["formats"])]
    return dict(inputs={str(p):r.t.digest(p) for p in files},strengths=list(GRID),
                criterion="no lost parent answers and positive complete pair gain in each KV format, maximize worst pair gain then minimize strength"),spec


def generate(out):
    recipe,spec = plan()
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(recipe))
    paths = {}
    for amount in GRID:
        path = out/f"{amount}.slie"
        raw = subprocess.check_output([TOOL,r.MODEL,PATHS["opening"],path,str(amount),"--parent",PATHS["contrast"]],
                                      text=True,timeout=60)
        info = dict(x.split("\t") for x in raw.splitlines())
        verify(PATHS["contrast"],PATHS["opening"],path,amount,info)
        (out/f"{amount}.json").write_text(json.dumps(info))
        paths[amount] = path
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            for amount,path in paths.items():
                raw = path.read_bytes()
                slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
                try:
                    rows = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][128:192]))
                    (out/f"{fmt}-{amount}.json").write_text(json.dumps(rows))
                    print(fmt,amount,flush=True)
                finally:
                    check(e._retire(slot),"retire")


def choose(results):
    eligible = []
    for amount in GRID:
        entries = [results[fmt][amount] for fmt in ("fp32","int8","int4")]
        worst = min(x["pair_delta"] for x in entries)
        if worst>0 and not any(x["losses"] for x in entries):
            eligible.append((worst,-amount))
    return -max(eligible)[1] if eligible else None


def audit(out):
    recipe,spec = plan()
    check(r.read(out/"plan.json")==recipe,"plan")
    for amount in GRID:
        verify(PATHS["contrast"],PATHS["opening"],out/f"{amount}.slie",amount,r.read(out/f"{amount}.json"))
    tasks = spec["tasks"][128:192]
    rules = [transfer.specification(t)[1:] for t in tasks]
    results,memo = {},{}
    for fmt in spec["formats"]:
        banks = {0:r.read(ORIGINAL/"contrast"/f"{fmt}-transfer.json")[128:192]}
        banks.update({k:r.read(out/f"{fmt}-{k}.json") for k in GRID})
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for bank in banks.values() for row in bank for x in row})
        results[fmt] = {}
        for amount,bank in banks.items():
            statuses = []
            for i,(t,row,n) in enumerate(zip(tasks,bank,spec["lengths"][128:192],strict=True)):
                line = transfer.line(row,pieces,n)
                key = tuple(t[:4]),line
                if key not in memo:
                    a,b = [transfer.verify(*t[2:4],line,fn,limit=64) for fn in rules[i]]
                    check(a==b,"rules")
                    memo[key] = a.status
                statuses.append(memo[key])
            pairs = sum(statuses[i]==statuses[i+1]=="pass" for i in range(0,64,2))
            if amount==0:
                base,original = statuses,pairs
            results[fmt][amount] = dict(transfer.changes(base,statuses),pairs=pairs,pair_delta=pairs-original)
    return dict(results=results,selected=choose(results))


if __name__=="__main__":
    if sys.argv[1]=="generate":
        generate(Path(sys.argv[2]))
    else:
        check(sys.argv[1]=="audit","mode")
        print(json.dumps(audit(Path(sys.argv[2]))))
