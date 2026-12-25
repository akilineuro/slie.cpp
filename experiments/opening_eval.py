"""First-token refit evaluation. Frozen wording and argument pairs, offline only."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.opening_replay import trial,exp,read


class Pair(exp.Expression):
    @property
    def prompt(self):
        rule = {"^":"different","&":"both set","|":"not both clear"}[self.target]
        return (f"def {self.name}({self.left}, {self.right}):\n"
                f'    """Build an integer from two integers. Include a bit exactly when the input bits there are {rule}."""\n    return')


def groups():
    data = {}
    for label,left,right in (("vectors","incoming_vector","outgoing_vector"),
                              ("masks","incoming_mask","outgoing_mask")):
        for suffix,ops,verb in (("","^"*8,"changed"),("_controls","&&&&||||","control")):
            data[label+suffix] = [Pair(f"{verb}_{noun}_{label}",left,right,op)
               for noun,op in zip("alder thicket banjo chisel prism turnip spruce mandolin".split(),ops,strict=True)]
    return data


def tasks():
    bank = groups()
    fresh = sum(bank.values(),[])
    dev = sum(trial.groups(trial.FOLLOWUP).values(),[])
    known = trial.HISTORY+trial.FRESH+dev
    used = {arg for t in known if isinstance(t,exp.Expression) for arg in (t.left,t.right)}
    if (len({t.prompt for t in known+fresh})!=len(known)+32 or
            len({t.name for t in known+fresh})!=len(known)+32 or
            any(t.left in used or t.right in used for t in fresh)):
        raise ValueError("fixture overlap")
    return dev,fresh


def run(source,out,model,backend,history):
    info = read(out,"raised")
    stats = info["stats"]
    spec = read(source,"protocol")
    parent,child = source/"child.slie",out/"raised.slie"
    if (trial.fit.validate(parent.read_bytes(),child.read_bytes(),int(stats["refit_token"]))!=info["component"]
            or stats["parent_id"]!=spec["adapters"]["child"] or info["release"] is not False):
        raise ValueError("wrong candidate")
    dev,fresh = tasks()
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        head = engine._stage(child,stats["adapter_id"],stats["parent_id"])
        if history:
            rows,traces = trial.old.prior.measure(engine,head,trial.HISTORY)
            before = trial.old.correct(read(source,backend+"-history"),trial.HISTORY,read(source,backend+"-history-traces"))
            after = trial.old.correct(rows,trial.HISTORY,traces)
            summary = dict(parent=len(before),child=len(after),losses=sorted(before-after),
                           wins=sorted(after-before),missed=sorted(set(spec["repairs"])-after))
            print(backend,summary,flush=True)
            exp.save(out/(backend+"-history.json"),dict(summary=summary,rows=rows,traces=traces,release=False))
            return
        old = engine._stage(parent,stats["parent_id"],spec["adapters"]["ending"])
        report = {}
        for label,batch,arms in (("development",dev,dict(parent=old,child=head)),
                                 ("fresh",fresh,dict(base=0,parent=old,child=head))):
            records,passed = {},{}
            for name,slot in arms.items():
                rows,traces = trial.old.prior.measure(engine,slot,batch)
                if label=="development" and name=="parent" and traces!=read(source,backend+"-traces")["child"]:
                    raise ValueError("parent changed")
                passed[name]=trial.old.correct(rows,batch,traces)
                records[name]=dict(rows=rows,traces=traces)
            summary = dict(counts={k:len(v) for k,v in passed.items()},
                           wins=sorted(passed["child"]-passed["parent"]),
                           losses=sorted(passed["parent"]-passed["child"]))
            if label=="development":
                summary["missed"]=sorted(set(info["repairs"])-passed["child"])
            else:
                summary["groups"]={k:{a:sum(t.name in p for t in ts) for a,p in passed.items()}
                                   for k,ts in groups().items()}
            print(backend,label,summary,flush=True)
            report[label]=dict(summary=summary,records=records,
                tasks=[dict(name=t.name,prompt=t.prompt,target=t.target) for t in batch])
    exp.save(out/(backend+".json"),dict(report=report,adapter=stats["adapter_id"],release=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("backend",choices=trial.old.BACKENDS)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--history",action="store_true")
    run(**vars(parser.parse_args()))
