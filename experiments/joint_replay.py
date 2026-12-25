"""Fit two witnessed lost bitwise repairs while retaining the subtraction guard."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import replay_regression as old
from experiments.fallback_tasks import queries
from experiments.wording_eval import status

fit, crossed = old.fit, old.crossed
ARMS = ("base","varied","protected","joint")
POLICY = ("Offline only. Require both lost bitwise answers and the witnessed subtraction, "
          "perfect original and augmented training cases, no lost prior successes on any "
          "diagnostic or fresh group, and more correct answers and complete triples than "
          "base in every fresh bitwise condition. Evaluate on both CPU and Metal.")


def fresh():
    groups = {}
    for k,tasks in old.holdout().items():
        prefix = "quantity_" if k=="math" else "evaluate_"
        groups[k] = [old.prior.rename(t,prefix+("heather","fern","dahlia","lily")[i//3])
                     for i,t in enumerate(tasks)]
    return groups


def verified(task,query,answers,failures):
    if (len(answers)!=len(fit.BACKENDS) or not failures or
            len({row["line"] for row in answers})!=1 or task.prompt!=query.prompt):
        raise ValueError("missing matched repair")
    for rows,proof,test in ((answers,"correct","pass"),(failures,"wrong","fail")):
        for row in rows:
            if status(task,row)["status"]!=proof or fit.assess(query,row)!=test:
                raise ValueError("unverified trajectory")
    return answers[0]["line"]+"\n"


def design(a):
    prior = old.design(a.root,a.source,a.trial,a.model,a.build)
    spec,rows,diagnostics,transfer,saved = prior
    protected = old.prior.evaluate.check_protocol(spec,a.replay,a.model)
    if old.judge(a.replay,protected,prior)!=fit.read(a.replay,"results"):
        raise ValueError("subtraction decision mismatch")
    history = {b:fit.read(a.replay,b)["trials"] for b in fit.BACKENDS}
    panels = {**{"old_"+k:v for k,v in diagnostics.items()}, **transfer}
    controls = {}
    for device,data in history.items():
        controls[device] = {}
        for k in panels:
            refs = [data["protected"]["metrics"][k]]
            if k not in ("old_source","old_added"):
                source = saved[device] if k.startswith("old_") else data
                refs.extend(source[arm]["metrics"][k.removeprefix("old_")] for arm in ("base","varied"))
            controls[device][k] = sorted(set().union(*(m["passed"] for m in refs)))
    repairs = []
    for key,name in (("both","evaluate_thistle__both_2"),("old_wording","derive_jasper__wording_0")):
        tasks = panels[key]
        task,query = next((t,q) for t,q in zip(tasks,queries({key:tasks}),strict=True) if t.name==name)
        answers,failed = [],[]
        for device,data in history.items():
            source = saved[device] if key.startswith("old_") else data
            answers.append(source["varied"]["entries"][key.removeprefix("old_")]["rows"][name])
            candidate = data["protected"]["entries"][key]["rows"][name]
            if not candidate["ok"]:
                failed.append(candidate)
        repairs.append((task,verified(task,query,answers,failed)))
    # The immutable base fails both bitwise examples. Put them among the
    # trainable repairs, never among the rows constrained to match base logits.
    if fit.exp.lines(rows)!=(a.replay/"fit.ids").read_text():
        raise ValueError("changed guard rows")
    new_rows = rows[:8]+fit.encode_examples(repairs,a.build,a.model)+rows[8:]
    holdout = fresh()
    seen = {t.prompt.splitlines()[0] for t in sum(panels.values(),[])+sum(old.prior.fresh(a.root).values(),[])}
    tasks = sum(holdout.values(),[])
    if len({t.prompt for t in tasks})!=60 or any(t.prompt.splitlines()[0] in seen for t in tasks):
        raise ValueError("fresh signature overlap")
    info = dict(policy=POLICY,release=False,model=spec["model"],varied=spec["source"],
                protected=protected,subtraction=spec["protected"],controls=controls,
                repairs={t.name:line for t,line in repairs},
                groups={k:[vars(t) for t in v] for k,v in {**panels,**{"fresh_"+k:v for k,v in holdout.items()}}.items()})
    return info,new_rows,panels,holdout


def groups(arm,panels,holdout):
    return {**(panels if arm=="joint" else {}),**{"fresh_"+k:v for k,v in holdout.items()}}


def run(a,info,digest,panels,holdout):
    trials = {}
    for arm in ARMS:
        with fit.exp.Engine(a.model,backend=a.action,concurrency=24,kv_bytes=96<<20) as engine:
            slot = 0
            if arm!="base":
                root = dict(varied=a.source/"varied",protected=a.replay,joint=a.out)[arm]
                slot = engine._stage(root/"repair.slie",digest if arm=="joint" else info[arm],fit.exp.BASE)
            tasks = groups(arm,panels,holdout)
            entries = {k:crossed.measure(engine,slot,v) for k,v in tasks.items()}
            metrics = crossed.scores(entries,tasks)
            trials[arm] = dict(entries=entries,metrics=metrics)
            print(a.action,arm,{k:(m["correct"],m["triples"]) for k,m in metrics.items()},flush=True)
    fit.exp.save(a.out/(a.action+".json"),dict(backend=a.action,head=digest,trials=trials,release=False))


def decide(metrics,controls,panels,holdout,spec):
    head = metrics["joint"]
    losses = {k:sorted(set(v)-set(head[k]["passed"])) for k,v in controls.items()}
    gains = {}
    for name in holdout:
        k = "fresh_"+name
        required = set().union(*(metrics[arm][k]["passed"] for arm in ARMS[:-1]))
        losses[k] = sorted(required-set(head[k]["passed"]))
        if name in crossed.CELLS:
            gains[k] = all(head[k][m]>metrics["base"][k][m] for m in ("correct","triples"))
    recovered = {t: t in head[k]["passed"] for k in panels for t in spec["repairs"]
                 if any(task.name==t for task in panels[k])}
    recovered[spec["subtraction"]] = spec["subtraction"] in head["old_math"]["passed"]
    trained = all(head[k]["correct"]==len(panels[k]) for k in ("old_source","old_added"))
    passed = (len(recovered)==3 and all(recovered.values()) and trained and not any(losses.values())
              and all(gains.values()))
    return dict(losses=losses,recovered=recovered,gains=gains,trained=trained,passed=passed)


def judge(out,info,digest,panels,holdout):
    result = {}
    for device in fit.BACKENDS:
        data = fit.read(out,device)
        if (data["backend"]!=device or data["release"] is not False or
                data["head"]!=digest or set(data["trials"])!=set(ARMS)):
            raise ValueError("trial identity")
        metrics = {}
        for arm,row in data["trials"].items():
            metrics[arm] = crossed.scores(row["entries"],groups(arm,panels,holdout))
            if metrics[arm]!=row["metrics"]:
                raise ValueError("changed scores")
        result[device] = decide(metrics,info["controls"][device],panels,holdout,info)
    return dict(devices=result,passed=all(v["passed"] for v in result.values()),release=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","source","trial","replay","out"):
        p.add_argument(arg,type=Path)
    p.add_argument("action",choices=("fit",*fit.BACKENDS,"judge","audit"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    a = p.parse_args()
    info,rows,panels,holdout = design(a)
    if a.action in ("fit","audit"):
        fit.fit_rows(info,rows,10,a.out,a.model,a.build,a.action=="audit")
    digest = old.prior.evaluate.check_protocol(info,a.out,a.model)
    if a.action in fit.BACKENDS:
        run(a,info,digest,panels,holdout)
    elif a.action in ("judge","audit"):
        report = judge(a.out,info,digest,panels,holdout)
        if a.action=="judge":
            fit.exp.save(a.out/"results.json",report)
        elif report!=fit.read(a.out,"results"):
            raise ValueError("changed judgment")
        print(report)
