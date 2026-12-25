"""Offline post-hoc comparison. Fit all rotations in the six training cases."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_labels import check,digest,run_batch,replay,payload,verify,q,panel


def balanced(rows):
    return {rows[k]["prompt"]:" "+"AB"[rows[k]["label"]]
            for i in range(6) for j in range(4) for k in [f"direct/{i}/{j}"]}


def run(build,model,source,out):
    rows=panel()
    plan=json.loads((source/"plan.json").read_text())
    base=json.loads((source/"base.json").read_text())
    trainer=build/"slie-fit-down"
    check(plan["model"]==digest(model) and plan["trainer"]==digest(trainer)
          and plan["rows"]==rows and plan["cli"]==digest(build/"slie"),"changed trial")
    out.mkdir(mode=0o700,exist_ok=False)
    plan.update(exploratory=True,balanced=digest(__file__),source_digest=digest(source/"base.json"))
    (out/"plan.json").write_text(json.dumps(plan))
    body,counts=payload(build/"slie",model,balanced(rows),{})
    path=out/"candidate.slie"
    start=time.monotonic()
    data=subprocess.check_output([trainer,model,path,"--seed","42","--share-prefix",
                 "--batch-suffixes","--no-loss-stop"],input=body,timeout=600)
    info=dict(line.split("\t") for line in data.decode().splitlines())
    verify(path,info,counts)
    print(info,flush=True)
    (out/"fit.json").write_text(json.dumps(dict(info=info,counts=counts,seconds=time.monotonic()-start,
                   input_sha256=hashlib.sha256(body).hexdigest())))
    with q.Engine(model,slots=2048,backend="metal",q8=False,concurrency=4) as engine:
        check(plan["engine"]==digest(engine._lib._name),"changed engine")
        slot=engine._stage(path,info["adapter_id"],q.BASE,final_down=True)
        try:
            candidate=replay(engine,slot,rows,plan["tokens"])
        finally:
            check(engine._retire(slot),"retire failed")
        check(run_batch(engine,0,rows,plan["tokens"],4)==base[0],"base drift")
    (out/"base.json").write_bytes((source/"base.json").read_bytes())
    (out/"candidate.json").write_text(json.dumps(candidate,allow_nan=False))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
