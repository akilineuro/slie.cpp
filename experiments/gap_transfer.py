"""Regenerate the complete development panel at the best loss-free token screen setting."""
import csv
import json
import os
from pathlib import Path
import sys
from cumulative_transfer import TARGET,PATHS,panel,transfer
from token_gaps import ROOT,prepare,r,check
from gap_strength import STEPS,verify,parse
from audit_cumulative import evaluate,range_checks,OUT,fit

FOLDER = ROOT/"strength"
DEST = ROOT/"transfer"


def select(results):
    valid = []
    for k in STEPS:
        if all(k in d["wins"] for d in results if d["case"]["role"]=="loss"):
            valid.append((sum(k in d["wins"] for d in results if d["case"]["role"]=="repair"),-k))
    check(valid and max(valid)[0]>0,"no loss-free improvement")
    return -max(valid)[1]


def setup():
    spec,_ = prepare()
    check(spec==r.read(ROOT/"plan.json"),"source")
    results = r.read(FOLDER/"results.json")
    check([d["case"] for d in results]==spec["cases"],"coverage")
    amount = select(results)
    path = FOLDER/f"{amount}.slie"
    p,c = PATHS["full"],PATHS["child"]
    data = path.read_bytes()
    verify(p,c,path,amount,dict(source_id=c.read_bytes()[-32:].hex(),parent_id=p.read_bytes()[-32:].hex(),
           strength=str(amount),adapter_id=data[-32:].hex(),recipe_id=data[56:88].hex()))
    source = panel()
    return dict(source,adapter=r.t.digest(path),amount=amount,screen=r.t.digest(FOLDER/"results.json")),path


def generate():
    spec,path = setup()
    DEST.mkdir(mode=0o700,exist_ok=False)
    (DEST/"plan.json").write_text(json.dumps(spec))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            raw = path.read_bytes()
            slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
            try:
                start = e.stats()["processed"]
                bank = transfer.collect(e,slot,spec)
                cost = e.stats()["processed"]-start
                check(cost==sum(n-2048+len(row)-1 for row,n in zip(bank,spec["lengths"],strict=True)),"cost")
                (DEST/f"{fmt}.json").write_text(json.dumps(bank))
                print(fmt,len(bank),cost,flush=True)
            finally:
                check(e._retire(slot),"retire")


if __name__=="__main__":
    generate()
