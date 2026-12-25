"""Independently reconstruct synthetic divergence labels and compare Metal generations."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_divergence as trial
from experiments.down_divergence import q,paired
from experiments.collect_operator_choices import score_choices,PACKET
from experiments.audit_down_qualification import audit_margin


def reconstruct(ids,before,repeat,deadline):
    trial.verify(before,repeat)

    def record(task,first,end,replay):
        p = q.prompt(task)
        return q.Repair(q.SCOPE,deadline,first,ids[p+q.canonical(task)][:end],
                        True,True,True,True,replay_only=replay)

    _,labels,guards = trial.previous.plan(ids,record)[0]
    extras = []
    for task in trial.MATCHED:
        p = q.prompt(task)
        row = repeat[p]
        verdict = trial.check(task,bytes.fromhex(row["raw"]))
        if not verdict.witness:
            continue
        prefix = ids[p]
        desired = ids[p+" "+task[2]]
        generated = prefix+tuple(row["generated"])
        if len(generated)<len(desired):
            raise ValueError("truncated answer")
        if generated[:len(desired)]!=desired:
            pos = len(os.path.commonprefix([generated,desired]))
            extras.append(record(task,pos,pos+1,False))
    if len(extras)!=3:
        raise ValueError("unexpected number of repairs")
    jobs = [("operators",labels,guards),("divergence",labels+extras,guards)]
    return paired.attach_paths(jobs,trial.BANKS,ids,before,repeat,deadline,trial.OBSERVED,trial.OBSERVED)


def metal_replay(model,paths,*,banks=trial.BANKS):
    tasks = sum(banks.values(),[])
    rows = {}
    for width in (1,4):
        with q.Engine(model,slots=512,concurrency=4,backend="metal",q8=False) as engine:
            versions = {"base":0}
            for digest,path in paths.items():
                versions[digest] = engine._stage(path,digest,q.BASE,final_down=True)
            rows[str(width)] = {name:q.trace(engine,slot,tasks,width) for name,slot in versions.items()}
            for slot in versions.values():
                if slot and not engine._retire(slot):
                    raise ValueError("Metal retirement failed")
    return rows


def collect(build,model,previous,metal=False):
    a,b = [json.loads((previous/(name+".json")).read_text()) for name in ("assignment","margin")]
    audit_margin(a,b)
    cli = build/"slie"
    ids = q.encode(cli,model,sum(trial.BANKS.values(),[]))
    jobs = reconstruct(ids,a["before"],a["repeat"],time.time()+1200)
    with tempfile.TemporaryDirectory() as tmp, q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        paths = {}
        for name,labels,guards in jobs:
            d = q.Deployment(engine,q.SCOPE,mode="manual")
            c = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/name,
                    [d.collect(r) for r in labels],replay_keys=[d.collect(r) for r in guards],
                    requested=True,compact=True,fixed_norm=True,training_threads=4)
            if c.digest in paths or c.parent!=q.BASE:
                raise ValueError("invalid independent fit")
            paths[c.digest] = c.path
            print("refit",name,c.digest,file=sys.stderr,flush=True)
        tasks = trial.MATCHED+[t for group in trial.TRIPLES for t in group]+[PACKET]
        result = score_choices(cli,model,ids,paths,tasks)
        result["norms"] = [trial.measure_norm(path) for path in paths.values()]
        if metal:
            result["metal"] = metal_replay(model,paths)
        return result


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    metal = sys.argv[1:2]==["--metal"]
    print(json.dumps(collect(*map(Path,sys.argv[2 if metal else 1:]),metal=metal),
                     indent=2,allow_nan=False))
