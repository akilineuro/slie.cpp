"""Matched first-update ablation. Protect correct development siblings as well."""
import json
from pathlib import Path
import sys

from audit_replay_cycles import trial, check, artifact, audit, outcomes, change, validate_fit
from replay_cycles import rr, SEEDS, t, c, BUILD, MODEL, correct


def plan(source,seed):
    folder=source/str(seed)
    paths=[__file__,Path(__file__).with_name("audit_replay_cycles.py"),folder/"0.json",folder/"1.json"]
    return dict(inputs={str(p):t.digest(p) for p in paths},seed=seed,source=trial.plan())


def split(data):
    errors,replay=trial.examples(data,1)
    siblings=[(q,f" {n}\n") for (q,n),answer in zip(trial.tasks()["dev"],data["dev"],strict=True)
              if correct(answer,n)]
    check(len(siblings)+len(errors)==8 and len(replay)==8,"split mismatch")
    return errors,replay+siblings


def main(mode,source,out,seed):
    check(seed in SEEDS,"seed")
    folder=source/str(seed)
    out=out/str(seed)
    spec=plan(source,seed)
    audit(source,seed)
    parent=json.loads((folder/"0.json").read_text())
    errors,replay=split(parent["answers"])
    if mode=="run":
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
        path,fit=rr.fit(out,artifact(folder,0),"redirect",errors,replay)
        data=dict(fit=fit)
        if path:
            check(fit["parent_id"]==parent["fit"]["adapter_id"],"parent drift")
            with c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
                check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"),"wrong library")
                data.update(answers=trial.evaluate(engine,path,fit),digest=t.digest(path))
        (out/"result.json").write_text(json.dumps(data,allow_nan=False))
    check(mode in ("run","audit") and json.loads((out/"plan.json").read_text())==json.loads(json.dumps(spec)),
          "input drift")
    data=json.loads((out/"result.json").read_text())
    path=out/"redirect.slie"
    if data==dict(fit=dict(rejected=True)):
        check(not path.exists(),"unexpected artifact")
        print(seed,"no improvement")
        return
    fit=data["fit"]
    validate_fit(fit,parent["fit"]["adapter_id"],len(errors),len(replay))
    check(data["digest"]==t.digest(path) and path.read_bytes()[-32:].hex()==fit["adapter_id"],"artifact")
    before=outcomes(parent["answers"],spec["source"]["banks"])
    after=outcomes(data["answers"],spec["source"]["banks"])
    print(seed,json.dumps(dict(hits={k:sum(v) for k,v in after.items()},**change(before,after,1))))


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]))
