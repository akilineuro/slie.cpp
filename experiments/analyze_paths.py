"""Audit alternative replay drift and a prior regression separately from release metrics."""
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.collect_paths import REGRESSION, independent_paths
from experiments.down_paths import q
from experiments.down_scores import split
from experiments.token_traces import audit_answers
from experiments.analyze_divergence import analyze as analyze_traces, compare_rows


def drift(base,updated):
    if not base or len(base)!=len(updated):
        raise ValueError("incomplete replay evidence")
    diffs = []
    changes = 0
    for a,b in zip(base,updated,strict=True):
        if not a:
            raise ValueError("missing replay positions")
        for (i,x),(j,y) in zip(a,b,strict=True):
            changes += i!=j
            diffs.append(abs(x-y))
    return dict(count=len(diffs),changed_winners=changes,
                max_abs_loss_change=max(diffs),mean_abs_loss_change=mean(diffs))


def reached(prefix,generated,record):
    """Count protected predictions reached before the generated prefix diverges."""
    prompt = tuple(prefix)
    if not len(prompt)<=record.first<len(record.ids) or tuple(record.ids[:len(prompt)])!=prompt:
        raise ValueError("wrong replay prompt")
    tokens = prompt+tuple(generated)
    return sum(tokens[:i]==tuple(record.ids[:i]) for i in range(record.first,min(len(tokens),len(record.ids))))


def analyze(build,model,directory):
    generated = (directory/"generated.json").exists()
    from experiments import down_generated
    trial = down_generated if generated else down_generated.prior
    labels = ("paths","generated") if generated else ("existing","paths")
    result = analyze_traces(build,model,directory,trial=trial,labels=labels)
    data = json.loads((directory/"choices.json").read_text())
    names = data["names"]
    ids = q.encode(build/"slie",model,trial.DEVELOPMENT)
    a,b = [json.loads((directory/(label+".json")).read_text()) for label in labels]
    cpu = {"base":a["before"],labels[0]:a["after"],labels[1]:b["after"]}
    if generated:
        from experiments.collect_generated import reconstruct,independent_rows
        _,training,guards = reconstruct(ids,a["before"],a["repeat"],1e10)[1]
        proposed = trial.extra_rows(ids,a["before"],a["repeat"],training,guards)
        independent = independent_rows(ids,a["repeat"],1e10,training,guards)
        tasks = []
        for r in proposed:
            t, = [t for t in trial.DEVELOPMENT if r.ids[:len(ids[q.prompt(t)])]==ids[q.prompt(t)]]
            tasks.append(t)
    else:
        proposed = trial.paths(build/"slie",model,ids,1e10)
        independent = independent_paths(build/"slie",model,ids,1e10)
        tasks = trial.ALTERNATIVES
    if proposed!=independent:
        raise ValueError("different replay ranges")
    scores = split(data["replay_scores"],names,[r.first for r in proposed],[r.ids for r in proposed])
    if set(data["regression"])!=set(names):
        raise ValueError("wrong prior regression versions")
    p = q.prompt(REGRESSION)
    if REGRESSION in sum(trial.BANKS.values(),[]) or any(set(rows)!={p} for rows in data["regression"].values()):
        raise ValueError("invalid prior regression control")
    result["prior_traces"] = audit_answers(build/"slie",model,data["regression"].values())
    result["between_candidates"] = compare_rows(sum(trial.BANKS.values(),[]),cpu[labels[0]],cpu[labels[1]])
    for name,label in zip(names,("base",*labels),strict=True):
        result[label]["replay"] = drift(scores["base"],scores[name])
        result[label]["reached_positions"] = sum(
            reached(ids[q.prompt(t)],cpu[label][q.prompt(t)]["generated"],r)
            for t,r in zip(tasks,proposed,strict=True))
        row = data["regression"][name][p]
        verdict = trial.check(REGRESSION,bytes.fromhex(row["raw"]))
        result[label]["previous_or"] = dict(status=verdict.status,witness=verdict.witness,
                                            credited=q.semantic_hit(REGRESSION,row))
    if generated and result["base"]["reached_positions"]!=46:
        raise ValueError("incomplete generated replay")
    return result


if __name__=="__main__":
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
