"""Factorial diagnostic varying argument names and contracts under neutral function names."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.opening_eval import Pair,trial,exp,read
from experiments.mask_constants import prove

NOUNS = "alder thicket banjo chisel prism turnip spruce mandolin".split()
OPS = {"xor":"^","and":"&","or":"|"}


class Neutral(Pair):
    @property
    def prompt(self):
        function = self.name.split("__",1)[0]
        return super().prompt.replace("def "+self.name+"(","def "+function+"(",1)


def tasks():
    return [Neutral(f"compute_{noun}__{kind}_{op}",f"incoming_{kind}",f"outgoing_{kind}",symbol)
            for noun in NOUNS for kind in ("vector","mask") for op,symbol in OPS.items()]


def summarize(rows):
    batch = tasks()
    if set(rows)!={t.name for t in batch}:
        raise ValueError("incomplete matched set")
    labels = {t.name:prove(t,rows[t.name])["status"] for t in batch}
    result = {}
    for kind in ("vector","mask"):
        triples = [[f"compute_{noun}__{kind}_{op}" for op in OPS] for noun in NOUNS]
        counts = {op:sum(labels[triple[i]]=="correct" for triple in triples) for i,op in enumerate(OPS)}
        counts["all_three"] = sum(all(labels[n]=="correct" for n in triple) for triple in triples)
        counts["identical_lines"] = sum(len({rows[n]["line"] for n in triple})==1 for triple in triples)
        result[kind] = counts
    return result


def run(source,out,model,backend):
    fit = read(out,"raised")
    stats = fit["stats"]
    parent,child = source/"child.slie",out/"raised.slie"
    if trial.fit.validate(parent.read_bytes(),child.read_bytes(),int(stats["refit_token"]))!=fit["component"]:
        raise ValueError("wrong component")
    batch = tasks()
    report = {}
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        slots = dict(base=0,parent=engine._stage(parent,stats["parent_id"],read(source,"protocol")["adapters"]["ending"]),
                     child=engine._stage(child,stats["adapter_id"],stats["parent_id"]))
        for label,slot in slots.items():
            rows,traces = trial.old.prior.measure(engine,slot,batch)
            trial.old.correct(rows,batch,traces)
            result = summarize(rows)
            print(backend,label,result,flush=True)
            report[label]=dict(rows=rows,traces=traces,summary=result)
    exp.save(out/(backend+"-matched.json"),dict(report=report,release=False,adapter=stats["adapter_id"],
             prompts={t.name:t.prompt for t in batch}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("backend",choices=trial.old.BACKENDS)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    run(**vars(parser.parse_args()))
