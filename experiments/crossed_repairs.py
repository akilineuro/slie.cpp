"""Frozen paired test of operand and instruction changes in offline repair heads."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import name_transfer as previous
from experiments.fallback_tasks import CHANGED, make, queries, vocab
from experiments.trajectory_eval import measure, scores

fit=previous.fit
CELLS=("original","operands","wording","both")
ARMS=("base",*previous.ARMS)
RULE=("Offline only. The varied head must preserve all base and common successes including "
      "arithmetic, and beat base on both correct answers and complete triples in each bitwise "
      "cell on both devices. A robust repair is a base failure in all four cells corrected in "
      "every cell on both devices. Require at least one robust repair.")


def panels():
    groups={name:[] for name in (*CELLS,"math")}
    nouns="marble basalt garnet pumice copper quartz slate jasper".split()
    alternatives=(("upper_mask","lower_mask"),("red_bits","blue_bits"),
                  ("left_flags","right_flags"),("first_word","second_word"))
    for i,noun in enumerate(nouns):
        operands=(("west_mask","east_mask"),("green_bits","gold_bits"))[i%2]
        alternate=alternatives[(i+i//4)%4]
        seen=(vocab.TRAIN["flags"],CHANGED["flags"])[(i//2)%2]
        wording=("Build the result from flags {}.",seen[1])
        for cell in CELLS:
            left,right=alternate if cell in ("operands","both") else operands
            rules=wording if cell in ("wording","both") else seen
            groups[cell]+=make("derive_"+noun,left,right,cell,rules)
        groups["math"]+=make("total_"+noun,*alternate,"math",
                             ("Calculate the {} of these two numbers.",tuple(vocab.prior.ARITH.values())),
                             vocab.prior.ARITH)
    return groups


def protocol(root,source,model,build):
    plans=previous.design(root,build,model)
    if previous.report(source,plans,model)!=fit.read(source,"results"):
        raise ValueError("prior decision mismatch")
    groups=panels()
    earlier={t.prompt.splitlines()[0] for _,_,tasks in plans.values() for t in sum(tasks.values(),[])}
    all_tasks=sum(groups.values(),[])
    if len({t.prompt for t in all_tasks})!=120 or any(t.prompt.splitlines()[0] in earlier for t in all_tasks):
        raise ValueError("duplicate or reused prompts")
    heads={arm:fit.read(source/arm,"fit")["adapter_id"] for arm in previous.ARMS}
    return dict(model=plans["common"][0]["model"],heads=heads,policy=RULE,release=False,
                tasks={group:[vars(t) for t in tasks] for group,tasks in groups.items()})


def run(out,source,model,spec,backend):
    groups=panels()
    trials={}
    with fit.exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        for arm in ARMS:
            slot=0 if arm=="base" else engine._stage(source/arm/"repair.slie",spec["heads"][arm],fit.exp.BASE)
            entries={k:measure(engine,slot,batch) for k,batch in groups.items()}
            trials[arm]=dict(entries=entries,metrics=scores(entries,groups))
            print(backend,arm,{k:(v["correct"],v["triples"]) for k,v in trials[arm]["metrics"].items()},flush=True)
    fit.exp.save(out/(backend+".json"),dict(backend=backend,trials=trials,heads=spec["heads"],release=False))


def compare(metrics,groups):
    passed={arm:{k:set(v["passed"]) for k,v in results.items()} for arm,results in metrics.items()}
    losses={k:sorted((passed["base"][k]|passed["common"][k])-passed["varied"][k]) for k in groups}
    wins={k:all(metrics["varied"][k][metric]>metrics["base"][k][metric]
                for metric in ("correct","triples")) for k in CELLS}
    patterns={}
    for batch in zip(*(groups[k] for k in CELLS),strict=True):
        key=batch[0].name.split("__")[0]+" "+batch[0].target
        if key in patterns or any(t.name.split("__")[0]+" "+t.target!=key for t in batch):
            raise ValueError("unmatched cells")
        patterns[key]={arm:"".join("1" if t.name in passed[arm][k] else "0"
                                   for k,t in zip(CELLS,batch)) for arm in ARMS}
    robust=sorted(k for k,p in patterns.items() if p["base"]=="0000" and p["varied"]=="1111")
    return dict(patterns=patterns,losses=losses,wins=wins,robust=robust)


def judge(out,spec):
    groups=panels()
    decisions={}
    for backend in fit.BACKENDS:
        row=fit.read(out,backend)
        if (row["backend"]!=backend or row["heads"]!=spec["heads"] or row["release"] is not False
                or set(row["trials"])!=set(ARMS)):
            raise ValueError("wrong trial")
        metrics={}
        for arm,trial in row["trials"].items():
            metrics[arm]=scores(trial["entries"],groups)
            if metrics[arm]!=trial["metrics"]:
                raise ValueError("scores changed")
            for k in CELLS:
                for task,query in zip(groups[k],queries({k:groups[k]}),strict=True):
                    answer=trial["entries"][k]["rows"][task.name]
                    check=fit.assess(query,answer)
                    if check in ("pass","fail") and (check=="pass")!=answer["ok"]:
                        raise ValueError("independent verifier disagreement")
        decisions[backend]=compare(metrics,groups)
    shared=sorted(set.intersection(*(set(d["robust"]) for d in decisions.values())))
    passed=bool(shared) and all(all(d["wins"].values()) and not any(d["losses"].values())
                                for d in decisions.values())
    return dict(decisions=decisions,shared=shared,passed=passed,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","source","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("action",choices=("freeze",*fit.BACKENDS,"judge","audit"))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    a=parser.parse_args()
    spec=protocol(a.root,a.source,a.model,a.build)
    if a.action=="freeze":
        a.out.mkdir(exist_ok=False)
        fit.exp.save(a.out/"protocol.json",spec)
    elif fit.read(a.out,"protocol")!=spec:
        raise ValueError("changed protocol")
    elif a.action in fit.BACKENDS:
        run(a.out,a.source,a.model,spec,a.action)
    else:
        report=judge(a.out,spec)
        if a.action=="judge":
            fit.exp.save(a.out/"results.json",report)
        elif report!=fit.read(a.out,"results"):
            raise ValueError("changed decision")
        print("gate",report["passed"],"robust",report["shared"])
