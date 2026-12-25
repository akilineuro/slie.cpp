"""Fit complete verified continuations with the arithmetic replay from the operand study."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import trajectory as previous
from experiments.wording_eval import check
from experiments.contract_probe import batch_encode

vocab,exp,read=previous.vocab,previous.exp,previous.read
POLICY=("Require all training and replay answers, all fresh arithmetic, no lost frozen successes, "
        "and more verified bitwise expressions and triples on the new families on each backend. Offline only.")
TEMPLATES={
    "pixels":("The integers encode binary images. Set the output bit for a pixel if it is white in {}.",
              ("exactly one image","both images","at least one image")),
    "gates":("Apply a two-input {} gate independently to each pair of matching bits. Return the output integer.",
             ("exclusive OR","AND","inclusive OR")),
}


class Reserved(vocab.Task):
    @property
    def prompt(self):
        fn,tag=self.name.split("__")
        family=tag.split("_")[0]
        if family=="arithmetic":
            return super().prompt
        text,values=TEMPLATES[family]
        rule=text.format(values[vocab.OPS.index(self.target)])
        return f'def {fn}({self.left}, {self.right}):\n    """{rule}"""\n    return'


def groups():
    groups={k:previous.banks()[k] for k in ("train","replay")}
    for key,nouns,a,b in (("pixels","oak birch moss reed","source","dest"),
                          ("gates","iris ruby granite pearl","north","south")):
        groups[key]=[Reserved(f"combine_{noun}__{key}_{i}",a+s,b+s,op)
                     for noun,s in zip(nouns.split(),("_mask","_vector")*2,strict=True)
                     for i,op in enumerate(vocab.OPS)]
    groups["arithmetic"]=[Reserved(f"adjust_{noun}__arithmetic_{i}",x,y,op)
            for words,x,y in (("cedar basil kite marble","cost","charge"),
                              ("tiger cloud shell pebble","total","extra"))
            for noun in words.split() for i,op in enumerate(vocab.prior.ARITH)]
    return groups


def protocol(source,model):
    expected=previous.protocol(model,True)
    if expected!=read(source,"protocol"):
        raise ValueError("different operand study")
    known={t["prompt"].splitlines()[0] for spec in (expected,vocab.protocol(model))
           for bank in spec["banks"].values() for t in bank}
    tasks=groups()
    new=sum([tasks[k] for k in (*TEMPLATES,"arithmetic")],[])
    if len({t.prompt for t in new})!=48 or len({t.prompt.splitlines()[0] for t in new}-known)!=16:
        raise ValueError("invalid holdout")
    return dict(model=expected["model"],policy=POLICY,release=False,
                operator_adapter=read(source,"fit")["adapter_id"],
                banks={k:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in v]
                       for k,v in tasks.items()})


def continuation(t):
    return f" {t.left} {t.target} {t.right}\n"


def examples(source,model,build):
    tasks=groups()
    train=tasks["train"]
    texts=[x for t in train for x in (t.prompt,t.prompt+" "+t.left,t.prompt+continuation(t))]
    ids=batch_encode(build,model,texts+[t.prompt for t in tasks["replay"]])
    old=[list(map(int,line.split())) for line in (source/"fit.ids").read_text().splitlines()]
    guards=previous.operand_guards(train,old[:48],ids)
    replay=previous.replay_ids(tasks["replay"],read(source,"replay"),ids)
    if old[48:]!=replay+guards:
        raise ValueError("different replay or operands")
    rows=[]
    for t in train:
        answer=continuation(t)
        full=ids[t.prompt+answer]
        prefix=ids[t.prompt]
        if full[:len(prefix)]!=prefix or not check(t,answer.rstrip("\n")):
            raise ValueError("invalid training answer")
        rows.append([len(prefix),*full])
    return exp.lines(rows+replay),2*sum(len(r)-1-r[0] for r in rows),2*sum(len(r)-1-r[0] for r in replay)


def fit(source,out,model,build,audit):
    spec=protocol(source,model)
    text,targets,protected=examples(source,model,build)
    if not audit and not (out/"protocol.json").exists():
        exp.save(out/"protocol.json",spec)
        with (out/"fit.ids").open("x") as f:
            f.write(text)
    elif read(out,"protocol")!=spec or (out/"fit.ids").read_text()!=text:
        raise ValueError("changed inputs")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"answer.slie"
        log=subprocess.check_output([build/"slie-fit",model,path,"--sequence-margin","--dual-precision",
                    "--recompute-logits","--protect-last","12"],input=text,text=True,timeout=900)
        blob=path.read_bytes()
    stats=dict(line.split("\t") for line in log.splitlines())
    if (stats["targets"]!=str(targets) or stats["protected_targets"]!=str(protected)
            or stats["guarded_targets"]!=str(protected) or stats["parent_id"]!=exp.BASE
            or float(stats["max_protected_logit_drift"])!=0 or not float(stats["min_guard_margin"])>=.99999
            or not 0<=float(stats["training_nll"])<float(stats["initial_nll"])
            or blob[24:56].hex()!=spec["model"] or blob[-32:].hex()!=stats["adapter_id"]
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("invalid fit")
    if audit:
        if (out/"answer.slie").read_bytes()!=blob or read(out,"fit")!=stats:
            raise ValueError("reproduction failed")
    else:
        with (out/"answer.slie").open("xb") as f:
            f.write(blob)
        exp.save(out/"fit.json",stats)
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",action="store_true")
    fit(**vars(parser.parse_args()))
