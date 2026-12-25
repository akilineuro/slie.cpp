"""Compare a global adapter with request-level routing on disjoint synthetic code tasks."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import continuation as prev
from experiments.continuation_eval import artifact,measure,read,exp,BACKENDS
from experiments.trajectory_eval import scores

vocab=prev.vocab
NOUNS={
 "calibration":"birchwood lime tundra cedarwood willowtree thyme mossy vine pine coral reef wind clay brook leaf grain",
 "rename":"crown saddle quartzite ink glass tent crane rain trail falconry fernwood bronze fig frost linen rope",
 "arguments":"orange pepper snow music root blossom ribbon sun pin cake basket yarn silk hill snowdrop paint",
}
POLICY=("Use only exact instruction and ordered argument matches ignoring the function name. "
        "Enable each instruction triple only if the global head solves all three calibration prompts "
        "and improves at least one frozen answer on each backend. Freeze selection before scoring the test set. "
        "Require more correct answers and complete triples on renamed functions, no lost frozen successes, "
        "and byte-exact fallback outside support on both backends. No release.")


class Unseen(vocab.Task):
    @property
    def prompt(self):
        name,tag=self.name.split("__")
        if tag.startswith("arithmetic"):
            return super().prompt
        rule=("For two integers, produce an integer with a 1 at each bit index where "
              +("just one input has a 1","the two inputs both have a 1","at least one input has a 1")[vocab.OPS.index(self.target)]+".")
        return f'def {name}({self.left}, {self.right}):\n    """{rule}"""\n    return'


def tasks():
    result={}
    for split,words in NOUNS.items():
        batch=[]
        for i,t in enumerate(vocab.training()):
            name="calculate_"+words.split()[i//3]+"__"+t.name.split("__")[1]
            a,b=t.left,t.right
            if split=="arguments":
                a,b=a.replace("incoming","prior"),b.replace("outgoing","next")
            batch.append(vocab.Task(name,a,b,t.target))
        result[split]=batch
    result["wording"]=[Unseen(f"calculate_{n}__index_{i}","incoming_mask","outgoing_mask",op)
        for n in "wagon tulipwood strawberry village".split() for i,op in enumerate(vocab.OPS)]
    result["arithmetic"]=[Unseen(f"calculate_{n}__arithmetic_{i}","incoming_mask","outgoing_mask",op)
        for n in "birchleaf copper meadow lake".split() for i,op in enumerate(vocab.prior.ARITH)]
    return result


def protocol(source,model):
    old=read(source,"protocol")
    with model.open("rb") as stream:
        import hashlib
        model_id=hashlib.file_digest(stream,"sha256").hexdigest()
    if old["model"]!=model_id or old["release"] is not False:
        raise ValueError("checkpoint mismatch")
    _,adapter=artifact(None,source,"answer",old)
    groups=tasks()
    known={item["prompt"].splitlines()[0] for bank in old["banks"].values() for item in bank}
    signatures=set(known)
    for name,batch in groups.items():
        current={t.prompt.splitlines()[0] for t in batch}
        if current&signatures or len(current)*3!=len(batch) or len({t.prompt for t in batch})!=len(batch):
            raise ValueError("overlapping signatures")
        signatures.update(current)
    return dict(model=model_id,adapter=adapter,policy=POLICY,release=False,
                banks={k:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in v] for k,v in groups.items()})


def run(source,out,model,backend,split,arm,spec):
    groups={k:v for k,v in tasks().items() if (k=="calibration")== (split=="calibration")}
    if split=="test" and not (out/"selection.json").exists():
        raise ValueError("freeze routing first")
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        slot=engine._stage(source/"answer.slie",spec["adapter"],exp.BASE) if arm=="global" else 0
        entries={k:measure(engine,slot,batch) for k,batch in groups.items()}
    metrics=scores(entries,groups)
    exp.save(out/f"{backend}-{split}-{arm}.json",dict(backend=backend,split=split,
        adapter=spec["adapter"] if arm=="global" else exp.BASE,entries=entries,metrics=metrics,release=False))
    print(backend,split,arm,{k:(v["correct"],v["triples"],v["loops"]) for k,v in metrics.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("freeze",*BACKENDS))
    parser.add_argument("--split",choices=("calibration","test"),default="calibration")
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    a=parser.parse_args()
    spec=protocol(a.source,a.model)
    if a.action=="freeze":
        exp.save(a.out/"protocol.json",spec)
    else:
        if spec!=read(a.out,"protocol"):
            raise ValueError("protocol changed")
        for arm in ("base","global"):
            run(a.source,a.out,a.model,a.action,a.split,arm,spec)
