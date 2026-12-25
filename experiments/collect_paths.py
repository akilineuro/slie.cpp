"""Refit from independent tokens, probe the previous regression and replay on Metal."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_paths as trial
from experiments.down_paths import q
from experiments.collect_divergence import reconstruct,metal_replay,score_choices,PACKET
from experiments.audit_down_qualification import audit_divergence
from experiments.token_traces import vocabulary,audit_answers

REGRESSION = next(t for t in trial.prior.BANKS["retention"] if t[:2]==("|","state_delta"))


def independent_paths(cli,model,ids,deadline):
    selected = [t for t in trial.OBSERVED if t[0]=="|"]
    answers = [f" ({b} & {a}) | ({a} ^ {b})\n" for _,_,a,b,_ in selected]
    text = "".join((q.prompt(t)+s).encode().hex()+"\n" for t,s in zip(selected,answers,strict=True))
    raw = subprocess.check_output([cli,"tokenize-batch",model],input=text,text=True,timeout=30)
    full = [tuple(map(int,line.split())) for line in raw.splitlines()]
    pieces = vocabulary(cli,model,{i for seq in full for i in seq})
    records = []
    for task,answer,seq in zip(selected,answers,full,strict=True):
        trial.verified_path(task,answer)
        prefix = ids[q.prompt(task)]
        tail = [pieces[i][1] for i in seq[len(prefix):]]
        if (seq[:len(prefix)]!=prefix or b"".join(tail)!=answer.encode()
                or tail.count(b" &")!=1 or tail.count(b" ^")!=1):
            raise ValueError("unverified replay tokens")
        first = len(prefix)+tail.index(b" &")
        end = len(prefix)+tail.index(b" ^")+1
        records.append(q.Repair(q.SCOPE,deadline,first,seq[:end],True,True,True,True,replay_only=True))
    if len(records)!=6 or sum(len(r.ids)-r.first for r in records)!=46:
        raise ValueError("unexpected replay budget")
    return records


def collect(build,model,previous,metal=False):
    a,b = [json.loads((previous/(name+".json")).read_text()) for name in ("operators","divergence")]
    audit_divergence(a,b)
    cli = build/"slie"
    ids = q.encode(cli,model,sum(trial.BANKS.values(),[]))
    deadline = time.time()+1200
    audit_answers(cli,model,[a["repeat"]])
    _,labels,guards = reconstruct(ids,a["before"],a["repeat"],deadline)[1]
    extra = independent_paths(cli,model,ids,deadline)
    pivot = len(guards)-len(trial.OBSERVED)
    jobs = (("existing",guards),("paths",guards[:pivot]+extra+guards[pivot:]))
    return evaluate(build,model,metal,trial,ids,labels,jobs,b["evidence"]["digest"],extra)


def evaluate(build,model,metal,trial,ids,labels,jobs,expected,extra):
    cli = build/"slie"
    with tempfile.TemporaryDirectory() as tmp, q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        paths = {}
        regression = {"base":q.trace(engine,0,[REGRESSION],1)}
        for name,replay in jobs:
            d = q.Deployment(engine,q.SCOPE,mode="manual")
            c = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/name,
                    [d.collect(r) for r in labels],replay_keys=[d.collect(r) for r in replay],
                    requested=True,compact=True,fixed_norm=True,training_threads=4)
            if c.digest in paths or c.parent!=q.BASE or (not paths and c.digest!=expected):
                raise ValueError("invalid independent fit")
            paths[c.digest] = c.path
            print("refit",name,c.digest,file=sys.stderr,flush=True)
            slot = engine._stage(c.path,c.digest,q.BASE,final_down=True)
            regression[c.digest] = q.trace(engine,slot,[REGRESSION],1)
            if not engine._retire(slot):
                raise RuntimeError("retirement failed")
        payload = "".join(" ".join(map(str,(r.first,*r.ids)))+"\n" for r in extra)
        replay_scores = subprocess.check_output([cli,"compare-down",model,*paths.values()],
                                                  input=payload,text=True,timeout=120)
        tasks = trial.MATCHED+[t for group in trial.TRIPLES for t in group]+[PACKET]
        result = score_choices(cli,model,ids,paths,tasks)
        result.update(norms=[trial.measure_norm(path) for path in paths.values()],
                      regression=regression,replay_scores=replay_scores)
        if metal:
            result["metal"] = metal_replay(model,paths,banks=trial.BANKS)
        return result


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    metal = sys.argv[1:2]==["--metal"]
    print(json.dumps(collect(*map(Path,sys.argv[2 if metal else 1:]),metal=metal),
                     indent=2,allow_nan=False))
