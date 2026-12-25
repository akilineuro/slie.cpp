"""Replay complete verified arithmetic continuations in the sixteen-family fit."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import vocabulary as vocab
from experiments.wording_eval import measure, summary
from experiments.contract_probe import batch_encode

exp,read=vocab.exp,vocab.read
POLICY="Require every training expression and replay answer, all fresh arithmetic, more fresh bitwise answers and complete triples, and zero lost frozen successes on CPU and Metal. Offline only."


class Fresh(vocab.Task):
    @property
    def prompt(self):
        name,family=self.name.split("__")
        if family.startswith("arithmetic"):
            return super().prompt
        templates = {
            "sensors": ("An integer stores the status of many sensors, with one for active. "
                        "Return a mask for sensors active in {}.",
                        ("exactly one reading","both readings","at least one reading")),
            "votes": ("At every binary place, each input casts a vote of zero or one. "
                      "Return an integer with ones where the vote total {}.",
                      ("equals one","equals two","is positive")),
        }
        text,conditions=templates[family.split("_")[0]]
        rule=text.format(conditions[vocab.OPS.index(self.target)])
        return f'def {name}({self.left}, {self.right}):\n    """{rule}"""\n    return'


def banks():
    groups=dict(train=vocab.training(), replay=vocab.prior.groups()["replay"])
    for family,nouns,left,right in (
            ("sensors","fern terrace falcon lilac","start","finish"),
            ("votes","agate orchard barrel petal","initial","final")):
        groups[family]=[Fresh(f"encode_{noun}__{family}_{i}",left+suffix,right+suffix,op)
                        for noun,suffix in zip(nouns.split(),("_mask","_vector")*2,strict=True)
                        for i,op in enumerate(vocab.OPS)]
    groups["arithmetic"]=[Fresh(f"adjust_{noun}__arithmetic_{i}",left,right,op)
        for words,left,right in (("umber raven tulip marsh","credit","fee"),
                                 ("sprout window magnet sesame","price","tax"))
        for noun in words.split() for i,op in enumerate(vocab.prior.ARITH)]
    return groups


def protocol(model, operands=False):
    prior=vocab.protocol(model)
    groups=banks()
    known={t["prompt"] for bank in prior["banks"].values() for t in bank}
    fresh=sum([groups[k] for k in ("sensors","votes","arithmetic")],[])
    if len({t.prompt for t in fresh}-known)!=48:
        raise ValueError("overlapping prompts")
    return dict(model=prior["model"],policy=POLICY,release=False,
                **({"development_only":"full operands"} if operands else {}),
                banks={k:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in v]
                       for k,v in groups.items()})


def replay_ids(batch,entry,encoded):
    if summary(batch,entry)["correct"]!=len(batch):
        raise ValueError("unverified frozen replay")
    rows=[]
    for t in batch:
        prefix=encoded[t.prompt]
        trace=entry["traces"][t.name]
        rows.append([len(prefix),*prefix,*(token for token,_,_ in trace)])
    return rows


def operand_guards(train,records,encoded):
    """Guard both sides of the trained operator, including the line boundary."""
    guards=[]
    for t,record in zip(train,records,strict=True):
        prompt=encoded[t.prompt]
        left=encoded[t.prompt+" "+t.left]
        target=record[1:]
        answer=encoded[t.prompt+" "+t.left+" "+t.target+" "+t.right+"\n"]
        if (left[:len(prompt)]!=prompt or not len(prompt)<len(left) or target[:-1]!=left
                or record[0]!=len(left) or answer[:len(target)]!=target or len(answer)<=len(target)):
            raise ValueError("invalid operator split")
        guards.extend(([len(prompt),*left],[len(target),*answer]))
    return guards


def inputs(source,model,build,operands=False):
    if read(source,"protocol")!=vocab.protocol(model):
        raise ValueError("changed reference protocol")
    text=vocab.examples(model,build)
    if text!=(source/"fit.ids").read_text():
        raise ValueError("changed reference examples")
    batch=banks()["replay"]
    encoded=batch_encode(build,model,[t.prompt for t in batch])
    with exp.Engine(model,backend="cpu",concurrency=24,kv_bytes=96<<20) as engine:
        entry=measure(engine,0,batch)
    rows=replay_ids(batch,entry,encoded)
    old=text.splitlines(keepends=True)
    if len(old)!=92:
        raise ValueError("unexpected training layout")
    for i,row in enumerate(rows):
        operator=list(map(int,old[48+i].split()))
        if operator[1:]!=row[1:1+len(operator)-1]:
            raise ValueError("frozen replay diverged before original operator")
    if operands:
        train=banks()["train"]
        texts=[x for t in train for x in (t.prompt,t.prompt+" "+t.left,
                t.prompt+" "+t.left+" "+t.target+" "+t.right+"\n")]
        guards=operand_guards(train,[list(map(int,line.split())) for line in old[:48]],
                              batch_encode(build,model,texts))
        protected=rows+guards
        return entry,"".join(old[:48])+exp.lines(protected),2*sum(len(r)-1-r[0] for r in protected)
    return entry,"".join(old[:48])+exp.lines(rows)+"".join(old[60:]),2*(32+sum(len(r)-1-r[0] for r in rows))


def fit(source,out,model,build,audit,operands=False):
    spec=protocol(model,operands)
    entry,text,protected=inputs(source,model,build,operands)
    if not audit and not (out/"protocol.json").exists():
        exp.save(out/"protocol.json",spec)
        exp.save(out/"replay.json",entry)
        with (out/"fit.ids").open("x") as f:
            f.write(text)
    elif (read(out,"protocol")!=spec or read(out,"replay")!=entry or
          (out/"fit.ids").read_text()!=text):
        raise ValueError("inputs differ")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"full.slie"
        raw=subprocess.check_output([build/"slie-fit",model,path,"--sequence-margin","--dual-precision",
                                     "--protect-last",str(len(text.splitlines())-48)],input=text,text=True,timeout=600)
        blob=path.read_bytes()
    stats=dict(line.split("\t") for line in raw.splitlines())
    if (stats["targets"]!="96" or stats["protected_targets"]!=str(protected)
            or stats["guarded_targets"]!=str(protected) or stats["parent_id"]!=exp.BASE
            or float(stats["max_protected_logit_drift"])!=0 or not float(stats["min_guard_margin"])>=.99999
            or not 0<=float(stats["training_nll"])<float(stats["initial_nll"])
            or blob[24:56].hex()!=spec["model"] or blob[-32:].hex()!=stats["adapter_id"]
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("invalid fit")
    if audit:
        if (out/"full.slie").read_bytes()!=blob or read(out,"fit")!=stats:
            raise ValueError("reproduction failed")
    else:
        with (out/"full.slie").open("xb") as f:
            f.write(blob)
        exp.save(out/"fit.json",stats)
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--operands",action="store_true")
    parser.add_argument("--audit",action="store_true")
    fit(**vars(parser.parse_args()))
