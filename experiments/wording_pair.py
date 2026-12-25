"""Change the instruction on one of two matched signed subtraction witnesses."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import multi_witness as prev

fit,old,crossed=prev.fit,prev.old,prev.crossed


def probes():
    task=next(t for t in prev.discovery() if t.name=="total_agate__probe_2")
    original=task.prompt.split('"""')[1]
    phrases=("the first input minus the second","the first number minus the second",
             "the first value minus the second value","the first argument minus the second one",
             "the signed difference of these two numbers","the difference between these numbers in order",
             "the difference of these numbers in argument order","the difference in argument order of these two values")
    rules=[f"{verb} {phrase}." for phrase in phrases
           for verb in ("Compute","Find","Calculate","Return","Give","Determine")]
    return [replace(task,name=f"agate_variant_{i}",prompt=task.prompt.replace(original,rule))
            for i,rule in enumerate(rules)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","source","trial","replay","joint","out","matched","dest"):
        p.add_argument(k,type=Path)
    p.add_argument("action",choices=("discover","fit","run","judge","audit",*fit.BACKENDS))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    a=p.parse_args()
    if a.action=="discover":
        a.dest.mkdir(mode=0o700)
        parent=fit.read(a.source/"varied","fit")["adapter_id"]
        tasks=probes()
        for b in fit.BACKENDS:
            entries={arm:prev.collect(a,b,arm,parent,fit.exp.BASE,{"probe":tasks})["probe"]
                     for arm in ("base","varied")}
            fit.exp.save(a.dest/(b+"_probe.json"),dict(backend=b,parent=parent,
                         tasks=[vars(t) for t in tasks],entries=entries))
            print(b,[i for i,t in enumerate(tasks) if entries["base"]["rows"][t.name]["ok"]
                     and not entries["varied"]["rows"][t.name]["ok"]],flush=True)
        print(prev.witnesses(a,tasks)[0])
        return
    execute(a)


def panels():
    groups={}
    paraphrase=("Work out {}.",("the sum of both inputs","the product of both inputs",
                                 "what remains after subtracting the second input from the first"))
    for i,noun in enumerate("acorn chestnut beech cypress walnut hickory sycamore tamarack".split()):
        for j,pair in enumerate((prev.PAIRS[i%4],(("left_mask","right_mask"),("cyan_bits","lime_bits"))[i%2])):
            for k,rule in zip((("same","wording"),("operands","both"))[j],(prev.ORIGINAL,paraphrase)):
                groups.setdefault(k,[]).extend(crossed.make("amount_"+noun,*pair,k,rule,prev.ARITH))
            key=("bits","changed_bits")[j]
            groups.setdefault(key,[]).extend(crossed.make("derive_"+noun,*pair,key,crossed.CHANGED["flags"]))
    return groups


def matched(a):
    spec,rows,history,new=old.design(a)
    single=prev.check(spec,a.out,a.model)
    if old.judge(a,spec,single,history,new)!=fit.read(a.out,"results") or fit.exp.lines(rows)!=(a.out/"fit.ids").read_text():
        raise ValueError("single trial changed")
    history=old.groups("extended",history,new)
    source=argparse.Namespace(**{**vars(a),"action":"verify","dest":a.matched})
    protocol,training,tests=prev.design(source,spec,rows,history,single)
    control=prev.train_checked(source,protocol,training)
    prior=prev.compare(source,history,tests,protocol,control)
    tasks={**{"prior_"+k:v for k,v in history.items()},**tests,"probe":prev.discovery()}
    return protocol,training,control,tasks,prior


def select(reference,keys,examples):
    if len(reference)!=31 or not keys or len(keys)!=len(examples):
        raise ValueError("unexpected repair split")
    chosen=examples[0]
    previous=reference[1]
    if (previous==chosen or previous[1+previous[0]:]!=chosen[1+chosen[0]:]
            or previous[-1]!=271 or previous[1:13]!=chosen[1:13]):
        raise ValueError("expected same function, completion and stop")
    return [reference[0],chosen,*reference[2:]]


def design(a):
    source,training,control,history,prior=matched(a)
    keys,examples,misses=prev.witnesses(a,probes())
    if source["repairs"]!=["total_jasper__math_2","total_agate__probe_2"]:
        raise ValueError("wrong control")
    fresh=panels()
    validate_split(history,fresh)
    selected=select(training,keys,examples)
    protocol=dict(model=source["model"],varied=source["varied"],control=control,release=False,
                  misses=misses,repairs=[source["repairs"][0],keys[0]],protected=29,
                  policy="First eligible variant in probe order. Preserve every earlier success. Improve signed subtraction and arithmetic triples in every fresh cell over matched control on both devices.",
                  tests={k:[vars(t) for t in v] for k,v in fresh.items()})
    return protocol,selected,training,history,fresh,prior


def execute(a):
    protocol,training,_,history,fresh,prior=design(a)
    run=a.action=="run"
    if run:
        a.action="fit"
    digest=prev.train_checked(a,protocol,training)
    heads=dict(base=fit.exp.BASE,varied=protocol["varied"],control=protocol["control"],diverse=digest)
    if run or a.action in fit.BACKENDS:
        for b in (fit.BACKENDS if run else [a.action]):
            collect(a,b,heads,history,fresh)
    if run or a.action in ("judge","audit"):
        from experiments.wording_decision import judge
        result=judge(a,heads,history,fresh,prior,protocol)
        if a.action=="audit":
            if result!=fit.read(a.dest,"results"):
                raise ValueError("decision changed")
        else:
            fit.exp.save(a.dest/"results.json",result)
        print("pass",result["passed"],flush=True)


def validate_split(history,fresh):
    previous=sum(history.values(),[])+probes()
    names={t.prompt.split("(")[0] for t in previous}
    tests=sum(fresh.values(),[])
    if len({t.prompt for t in tests})!=144 or any(t.prompt.split("(")[0] in names for t in tests):
        raise ValueError("name collision")
    rules={t.prompt.splitlines()[1] for t in previous}
    if any(t.prompt.splitlines()[1] in rules for k in ("wording","both") for t in fresh[k]):
        raise ValueError("wording collision")


def collect(a,b,heads,history,fresh):
    results={}
    for arm,h in heads.items():
        groups=dict(fresh)
        if arm in ("control","diverse"):
            groups["variants"]=probes()
        if arm=="diverse":
            groups.update({"history_"+k:v for k,v in history.items()})
        root=a.matched if arm=="control" else a.dest
        args=argparse.Namespace(**{**vars(a),"dest":root})
        stage="multi" if arm in ("control","diverse") else arm
        parent=heads["varied"] if stage=="multi" else fit.exp.BASE
        results[arm]=prev.collect(args,b,stage,h,parent,groups)
        print(b,arm,"completed",flush=True)
    fit.exp.save(a.dest/(b+".json"),dict(backend=b,heads=heads,entries=results))



if __name__=="__main__":
    main()
