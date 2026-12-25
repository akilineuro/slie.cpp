"""Controlled offline trial of function-name diversity in verified code repairs."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import repaired_fit as fit, repaired_eval as evaluate
from experiments.fallback_tasks import queries, banks
from experiments.wording_eval import status

ARMS=("common","varied")
PREFIX=("apply","process","compute","perform")
SUFFIX=("zinc","cobalt","brass","nickel")
TRANSFER=("renamed","operands","phrasing")
RULE=("Same source repairs, replay, new suffixes and matched token budgets. Change only the "
      "prefix of added function names. Both devices must pass the existing source and transfer "
      "gate with no lost base successes, plus perfect augmented training performance. For a "
      "diversity win require more renamed successes and complete triples than common on both "
      "devices and no lost common successes on any fresh panel. No deployment.")


def rename(t,name):
    old,tag=t.name.split("__")
    if not t.prompt.startswith("def "+old+"(") or not name.isidentifier() or name==old:
        raise ValueError("invalid function rename")
    return replace(t,name=name+"__"+tag,prompt="def "+name+t.prompt[4+len(old):])


def augmented(root,arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    tasks=fit.training(root)
    names={t.name.split("__")[0]:i for i,(t,_) in enumerate(tasks[:4])}
    fixtures=banks()
    public={t.name:q for t,q in zip(sum(fixtures.values(),[]),queries(fixtures),strict=True)}
    added=[]
    for task,line in tasks:
        i=names[task.name.split("__")[0]]
        prefix=PREFIX[i] if arm=="varied" else "resolve"
        other=rename(task,prefix+"_"+SUFFIX[i])
        row=dict(line=line.removesuffix("\n"),ended=line.endswith("\n"))
        if (fit.assess(public[task.name],row)!="pass" or status(other,row)["status"]!="correct"):
            raise ValueError("renamed example failed verification")
        added.append((other,line))
    return tasks[:4]+added[:4]+tasks[4:]+added[4:]


def fresh(root):
    old=fit.panels(root)
    result=dict(source=old["source"])
    prior={t.prompt.splitlines()[0] for t in sum(old.values(),[])+sum(banks().values(),[])}
    for arm in ARMS:
        prior.update(t.prompt.splitlines()[0] for t,_ in augmented(root,arm))
    for key,words in zip((*TRANSFER,"math"),(
            "almond walnut pecan hazelnut","fjord alpine canyon bayou",
            "soprano tenor baritone alto","moss birch alder pine"),strict=True):
        result[key]=[rename(t,"handle_"+words.split()[i//3]) for i,t in enumerate(old[key])]
    signatures={t.prompt.splitlines()[0] for k,b in result.items() if k!="source" for t in b}
    if len(signatures)!=16 or signatures&prior:
        raise ValueError("overlapping transfer signatures")
    return result


def design(root,build,model):
    tasks=fresh(root)
    plans={}
    for arm in ARMS:
        examples=augmented(root,arm)
        extra=sorted([t for t,_ in examples if t not in tasks["source"]],key=lambda t:t.name)
        groups=dict(tasks,added=extra)
        spec=dict(model=fit.read(root,"protocol")["model"],arm=arm,policy=RULE,release=False,
                  train=[dict(name=t.name,answer=line) for t,line in examples],
                  panels={k:[vars(t) for t in b] for k,b in groups.items()})
        rows=fit.encode_examples(examples,build,model)
        plans[arm]=(spec,rows,groups)
    for a,b in zip(plans["common"][1],plans["varied"][1],strict=True):
        if a[0]!=b[0] or a[1+a[0]:]!=b[1+b[0]:]:
            raise ValueError("unmatched prompt length or target tokens")
    return plans


def compare(metrics):
    common,varied=(metrics[arm]["trained"] for arm in ARMS)
    if metrics["common"]["base"]!=metrics["varied"]["base"]:
        raise ValueError("frozen generation mismatch")
    gate=evaluate.compare(metrics["varied"]["base"],varied)
    losses={k:sorted(set(common[k]["passed"])-set(varied[k]["passed"])) for k in (*TRANSFER,"math")}
    win=(gate["passed"] and varied["added"]["correct"]==12 and not any(losses.values()) and
         all(varied["renamed"][key]>common["renamed"][key] for key in ("correct","triples")))
    return dict(base_gate=gate,common_losses=losses,win=win)


def report(out,plans,model):
    results={b:{} for b in fit.BACKENDS}
    frozen={}
    for arm,(spec,rows,groups) in plans.items():
        folder=out/arm
        digest=evaluate.check_protocol(spec,folder,model)
        if (folder/"fit.ids").read_text()!=fit.exp.lines(rows):
            raise ValueError("training token mismatch")
        evaluate.judge(folder,digest,groups)
        for backend in results:
            trials=fit.read(folder,backend)["trials"]
            for k,v in trials["base"]["entries"].items():
                if k!="added" and frozen.setdefault((backend,k),v)!=v:
                    raise ValueError("frozen traces differ across arms")
            results[backend][arm]={}
            for name,trial in trials.items():
                metrics=trial["metrics"].copy()
                if name=="base":
                    metrics.pop("added")
                results[backend][arm][name]=metrics
    decisions={b:compare(v) for b,v in results.items()}
    return dict(decisions=decisions,win=all(d["win"] for d in decisions.values()),release=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("parent","root","out"):
        p.add_argument(arg,type=Path)
    p.add_argument("action",choices=("freeze","fit",*fit.BACKENDS,"judge","audit"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    a=p.parse_args()
    plans=design(a.root,a.build,a.model)
    spec={arm:v[0] for arm,v in plans.items()}
    if a.action=="freeze":
        if fit.judge(a.parent,a.root,a.model,a.build)!=fit.read(a.root,"results"):
            raise ValueError("failed source audit")
        a.out.mkdir(exist_ok=False)
        fit.exp.save(a.out/"protocol.json",spec)
    elif fit.read(a.out,"protocol")!=spec:
        raise ValueError("changed design")
    if a.action in ("fit","audit"):
        if fit.judge(a.parent,a.root,a.model,a.build)!=fit.read(a.root,"results"):
            raise ValueError("failed source audit")
        for arm,(plan,rows,_) in plans.items():
            fit.fit_rows(plan,rows,8,a.out/arm,a.model,a.build,a.action=="audit")
    if a.action in fit.BACKENDS:
        for arm,(plan,_,groups) in plans.items():
            folder=a.out/arm
            print(arm,flush=True)
            evaluate.run(folder,a.model,evaluate.check_protocol(plan,folder,a.model),groups,a.action)
    if a.action in ("judge","audit"):
        result=report(a.out,plans,a.model)
        if a.action=="judge":
            fit.exp.save(a.out/"results.json",result)
        elif result!=fit.read(a.out,"results"):
            raise ValueError("changed decision")
        print(result)
