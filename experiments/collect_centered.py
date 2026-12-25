"""Independently fit the matched ablation from the previous audited synthetic bank."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_centered as trial
from experiments.down_centered import q,paired,prior
from experiments.collect_operator_choices import score_choices
from experiments.audit_down_qualification import audit_alternative

TASKS = trial.MATCHED+[t for group in trial.TRIPLES for t in group]+[prior.PACKET]


def collect(build,model,previous,*,assignment=False,margin=False):
    from experiments import down_assignment,down_centered
    from experiments import down_margin
    if margin and assignment:
        raise ValueError("choose one trial")
    trial = down_margin if margin else down_assignment if assignment else down_centered
    tasks = trial.MATCHED+[t for group in trial.TRIPLES for t in group]+[prior.PACKET]
    a,b = [json.loads((previous/(name+".json")).read_text()) for name in ("conditional","alternative")]
    audit_alternative(a,b)
    before = a["before"]
    cli = build/"slie"
    ids = q.encode(cli,model,sum(trial.BANKS.values(),[]))
    deadline = time.time()+1500
    def record(task,first,end,replay):
        p = q.prompt(task)
        return q.Repair(q.SCOPE,deadline,first,ids[p+q.canonical(task)][:end],
                        True,True,True,True,replay_only=replay)
    with tempfile.TemporaryDirectory() as tmp, q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        repeat = q.trace(engine,0,trial.DEVELOPMENT,1)
        trial.verify(before,repeat)
        jobs = paired.attach_paths(trial.plan(ids,record),trial.BANKS,ids,before,repeat,deadline,
                                   trial.OBSERVED,trial.OBSERVED)
        paths = {}
        for name,labels,guards in jobs:
            d = q.Deployment(engine,q.SCOPE,mode="manual")
            c = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/name,
                    [d.collect(r) for r in labels],replay_keys=[d.collect(r) for r in guards],
                    requested=True,compact=True,center_triples=name=="centered",
                    match_triples=name if assignment or margin else None)
            if c.digest in paths or c.parent!=q.BASE:
                raise ValueError("invalid independent fit")
            paths[c.digest] = c.path
            print("refit",name,c.digest,file=sys.stderr,flush=True)
        result = score_choices(cli,model,ids,paths,tasks)
        if assignment or margin:
            result["norms"] = [trial.measure_norm(path) for path in paths.values()]
        return result


if __name__=="__main__":
    # Keep the full-sequence scoring reductions consistent with qualification.
    os.environ.setdefault("SLIE_THREADS","4")
    margin = sys.argv[1:2]==["--margin"]
    assignment = sys.argv[1:2]==["--assignment"]
    paths = sys.argv[2 if assignment or margin else 1:]
    print(json.dumps(collect(*map(Path,paths),assignment=assignment,margin=margin),
                     indent=2,allow_nan=False))
