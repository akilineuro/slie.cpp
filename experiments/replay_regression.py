"""Refit from the immutable checkpoint with one witnessed subtraction regression protected."""
import argparse
import operator
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import crossed_repairs as crossed
from experiments.wording_eval import status

fit=crossed.fit
prior=crossed.previous
ARMS=("base","varied","protected")
POLICY=("Do not promote. Both devices must recover the witnessed subtraction, preserve every "
        "previous base and varied success on the diagnostic and fresh panels, solve all original "
        "and augmented training cases, and gain correct answers and complete bitwise triples "
        "over base in every fresh cell. New names only. No generation-time hints.")


def holdout():
    groups={}
    for k,tasks in crossed.panels().items():
        group=[]
        for i,noun in enumerate(("thistle","nettle","crocus","clover")):
            prefix="amount_" if k=="math" else "evaluate_"
            group.extend(prior.rename(t,prefix+noun) for t in tasks[i*3:i*3+3])
        groups[k]=group
    return groups


def correction(task,base,failed):
    # Accept only a witnessed operator swap on the same two operands.
    if (task.target!="-" or not base["ended"] or not failed["ended"] or
            base["line"].strip()!=f"{task.left} - {task.right}" or
            failed["line"].strip()!=f"{task.left} ^ {task.right}" or
            status(task,base)["status"]!="correct"):
        raise ValueError("unexpected arithmetic regression")
    # The two whitelisted forms above must disagree on a fixed external case.
    def probe(line):
        symbol=line.split()[1]
        return {"-":operator.sub,"^":operator.xor}[symbol](6,3)
    if probe(base["line"])!=3 or probe(failed["line"])==3:
        raise ValueError("no counterexample")
    return base["line"]+"\n"


def design(root,source,trial,model,build):
    old=crossed.protocol(root,source,model,build)
    if fit.read(trial,"protocol")!=old or crossed.judge(trial,old)!=fit.read(trial,"results"):
        raise ValueError("invalid diagnostic source")
    diagnostics=crossed.panels()
    saved={b:fit.read(trial,b)["trials"] for b in fit.BACKENDS}
    repairs=[]
    for t in diagnostics["math"]:
        answers=[]
        for data in saved.values():
            a,b=(data[arm]["entries"]["math"]["rows"][t.name] for arm in ("base","varied"))
            if a["ok"] and not b["ok"]:
                answers.append(correction(t,a,b))
        if answers:
            if len(answers)!=len(saved) or len(set(answers))!=1:
                raise ValueError("device disagreement")
            repairs.append((t,answers[0]))
    if len(repairs)!=1:
        raise ValueError("expected one matched arithmetic failure")
    examples=prior.augmented(root,"varied")
    trained={"source":fit.panels(root)["source"]}
    trained["added"]=sorted((t for t,_ in examples if t not in trained["source"]),key=lambda t:t.name)
    groups={**trained,**diagnostics}
    fresh=holdout()
    prior_signatures={t.prompt.splitlines()[0] for t in sum(groups.values(),[])+sum(prior.fresh(root).values(),[])}
    more=sum(fresh.values(),[])
    if len({t.prompt for t in more})!=60 or any(t.prompt.splitlines()[0] in prior_signatures for t in more):
        raise ValueError("holdout overlaps")
    rows=fit.encode_examples(examples+repairs,build,model)
    if fit.exp.lines(rows[:-1])!=(source/"varied"/"fit.ids").read_text():
        raise ValueError("previous fit inputs changed")
    spec=dict(policy=POLICY,model=old["model"],source=old["heads"]["varied"],release=False,
              protected=repairs[0][0].name,answer=repairs[0][1],
              diagnostics={k:[vars(t) for t in v] for k,v in groups.items()},
              fresh={k:[vars(t) for t in v] for k,v in fresh.items()})
    return spec,rows,groups,fresh,saved


def run(source,out,model,digest,design,backend):
    spec,_,groups,fresh,_=design
    reports={}
    with fit.exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        for arm in ARMS:
            slot=0
            if arm!="base":
                path,head=(out,digest) if arm=="protected" else (source/"varied",spec["source"])
                slot=engine._stage(path/"repair.slie",head,fit.exp.BASE)
            tasks=dict(fresh)
            if arm=="protected":
                tasks.update({"old_"+k:v for k,v in groups.items()})
            entries={k:crossed.measure(engine,slot,b) for k,b in tasks.items()}
            metrics=crossed.scores(entries,tasks)
            reports[arm]=dict(entries=entries,metrics=metrics)
            print(backend,arm,{k:(v["correct"],v["triples"]) for k,v in metrics.items()},flush=True)
    fit.exp.save(out/(backend+".json"),dict(backend=backend,head=digest,trials=reports,release=False))


def losses(base,prior,current):
    return sorted((set(base["passed"])|set(prior["passed"]))-set(current["passed"]))


def judge(out,digest,design):
    spec,_,groups,fresh,saved=design
    decisions={}
    for backend in fit.BACKENDS:
        record=fit.read(out,backend)
        if (record["backend"]!=backend or record["head"]!=digest or set(record["trials"])!=set(ARMS)
                or record["release"] is not False):
            raise ValueError("trial identity")
        metrics={}
        for arm,row in record["trials"].items():
            tasks=dict(fresh)
            if arm=="protected":
                tasks.update({"old_"+k:v for k,v in groups.items()})
            metrics[arm]=crossed.scores(row["entries"],tasks)
            if metrics[arm]!=row["metrics"]:
                raise ValueError("changed evaluation")
        head=metrics["protected"]
        lost={k:losses(metrics["base"][k],metrics["varied"][k],head[k]) for k in fresh}
        for k in fresh:
            lost["old_"+k]=losses(saved[backend]["base"]["metrics"][k],
                                  saved[backend]["varied"]["metrics"][k],head["old_"+k])
        fixed=spec["protected"] in head["old_math"]["passed"]
        gains={k:all(head[k][m]>metrics["base"][k][m] for m in ("correct","triples"))
               for k in crossed.CELLS}
        passed=(fixed and not any(lost.values()) and all(gains.values())
                and all(head["old_"+k]["correct"]==len(groups[k]) for k in ("source","added")))
        decisions[backend]=dict(fixed=fixed,losses=lost,gains=gains,passed=passed)
    return dict(devices=decisions,passed=all(d["passed"] for d in decisions.values()),release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","source","trial","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("action",choices=("fit",*fit.BACKENDS,"judge","audit"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    a=parser.parse_args()
    data=design(a.root,a.source,a.trial,a.model,a.build)
    spec,rows=data[:2]
    if a.action in ("fit","audit"):
        fit.fit_rows(spec,rows,8,a.out,a.model,a.build,a.action=="audit")
    digest=prior.evaluate.check_protocol(spec,a.out,a.model)
    if a.action in fit.BACKENDS:
        run(a.source,a.out,a.model,digest,data,a.action)
    elif a.action in ("judge","audit"):
        result=judge(a.out,digest,data)
        if a.action=="judge":
            fit.exp.save(a.out/"results.json",result)
        elif result!=fit.read(a.out,"results"):
            raise ValueError("changed decision")
        print(result)
