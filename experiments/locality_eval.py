"""Select contracts on calibration data and audit actual mixed-version generation."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.locality import tasks,protocol,measure,read,exp,vocab,BACKENDS,scores
from slie_cpp.locality import ContractScope,contract_key

SCOPE="public-synthetic"
ARMS=("base","global","local")


def checked(out,spec,backend,split,arm,groups):
    saved=read(out,f"{backend}-{split}-{arm}")
    if (saved["backend"]!=backend or saved["split"]!=split or saved["release"] is not False
            or saved["adapter"]!=(exp.BASE if arm=="base" else spec["adapter"])
            or saved["metrics"]!=scores(saved["entries"],groups)):
        raise ValueError("evaluation mismatch")
    return saved


def choose(batch,marks):
    if len(marks)!=len(BACKENDS):
        raise ValueError("missing calibration backend")
    chosen=[]
    for i in range(0,len(batch),3):
        names={t.name for t in batch[i:i+3]}
        if len(names)!=3:
            raise ValueError("incomplete triple")
        if all(names<=adapted and names-frozen for frozen,adapted in marks):
            chosen.extend(range(i,i+3))
    return chosen


def selection(out,spec):
    batch=tasks()["calibration"]
    training=vocab.training()
    for t,u in zip(batch,training,strict=True):
        if contract_key(t.prompt) is None or contract_key(t.prompt)!=contract_key(u.prompt):
            raise ValueError("calibration changed more than function name")
    marks=[]
    for backend in BACKENDS:
        marks.append(tuple(set(checked(out,spec,backend,"calibration",arm,dict(calibration=batch))
                         ["metrics"]["calibration"]["passed"]) for arm in ARMS[:2]))
    indices=choose(batch,marks)
    return dict(indices=indices,model=spec["model"],adapter=spec["adapter"],scope=SCOPE,release=False)


def router(out,spec):
    plan=selection(out,spec)
    if plan!=read(out,"selection"):
        raise ValueError("routing changed")
    train=vocab.training()
    return ContractScope.from_prompts(spec["model"],spec["adapter"],SCOPE,[train[i].prompt for i in plan["indices"]])


def route(table,spec,prompt):
    return table.supports(prompt,model=spec["model"],adapter=spec["adapter"],scope=SCOPE)


class Routed:
    def __init__(self,engine,table,spec):
        self.engine=engine
        self.table=table
        self.spec=spec

    def _submit(self,slot,prompt,limit):
        return self.engine._submit(slot if route(self.table,self.spec,prompt) else 0,prompt,limit)

    def __getattr__(self,name):
        return getattr(self.engine,name)


def run(source,out,model,backend,spec,table,groups):
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        slot=engine._stage(source/"answer.slie",spec["adapter"],exp.BASE)
        routed=Routed(engine,table,spec)
        entries={k:measure(routed,slot,batch) for k,batch in groups.items()}
    metrics=scores(entries,groups)
    exp.save(out/f"{backend}-test-local.json",dict(backend=backend,split="test",
        adapter=spec["adapter"],entries=entries,metrics=metrics,release=False))
    print(backend,{k:(v["correct"],v["triples"],v["loops"]) for k,v in metrics.items()})


def judge(out,spec,table,groups):
    report={}
    for backend in BACKENDS:
        data={a:checked(out,spec,backend,"test",a,groups) for a in ARMS}
        summary={}
        for k,batch in groups.items():
            enabled=[]
            for t in batch:
                use=route(table,spec,t.prompt)
                if use:
                    enabled.append(t.name)
                ref=data["global" if use else "base"]["entries"][k]
                actual=data["local"]["entries"][k]
                if any(ref[key][t.name]!=actual[key][t.name] for key in ("traces","rows")):
                    raise ValueError("version routing changed generation")
            if k!="rename" and enabled:
                raise ValueError("unexpected support")
            frozen=set(data["base"]["metrics"][k]["passed"])
            summary[k]=dict(enabled=enabled)
            for a in ARMS:
                m=data[a]["metrics"][k]
                passed=set(m["passed"])
                summary[k][a]=dict(correct=m["correct"],triples=m["triples"],loops=m["loops"],
                                   gains=sorted(passed-frozen),losses=sorted(frozen-passed))
        report[backend]=summary
    gates={arm:all(not any(r[k][arm]["losses"] for k in groups) and
                   all(r["rename"][arm][m]>r["rename"]["base"][m] for m in ("correct","triples"))
                   for r in report.values()) for arm in ARMS[1:]}
    return dict(report=report,gates=gates,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("select","judge","audit",*BACKENDS))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    a=parser.parse_args()
    spec=protocol(a.source,a.model)
    if spec!=read(a.out,"protocol"):
        raise ValueError("changed protocol")
    groups={k:v for k,v in tasks().items() if k!="calibration"}
    if a.action=="select":
        plan=selection(a.out,spec)
        exp.save(a.out/"selection.json",plan)
        print(plan["indices"])
    elif a.action in BACKENDS:
        run(a.source,a.out,a.model,a.action,spec,router(a.out,spec),groups)
    else:
        report=judge(a.out,spec,router(a.out,spec),groups)
        if a.action=="judge":
            exp.save(a.out/"results.json",report)
        elif report!=read(a.out,"results"):
            raise ValueError("different verdict")
        print(report["gates"])
