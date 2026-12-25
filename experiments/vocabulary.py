"""Frozen 16-family comparison with disjoint development and confirmation banks."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import wording as prior
from experiments.contract_probe import batch_encode
from experiments.mask_constants import prove

exp,read=prior.exp,prior.read
OPS=prior.OPS
TRAIN={**prior.TRAIN,**prior.TEST,
    "flags":("Return the flags {}.",("set on just one side","shared by both sides","present on either or both sides")),
    "truth":("Compute the integer bit by bit, treating one as true. Apply {}.",
             ("exclusive disjunction","conjunction","inclusive disjunction")),
    "pairs":("Keep exactly the positions with input pairs {}.",("01 or 10","11","01, 10 or 11")),
    "positive":("For every bit, emit zero unless {}.",("the bits are unequal","both bits are set","at least one bit is set")),
    "named":("Return the bitwise {} of the arguments.",("XOR","AND","OR")),
    "toggle":("Treat the second integer as a mask. {} Return the resulting integer.",
              ("Toggle the selected bits of the first.","Clear the unselected bits of the first.","Set the selected bits of the first.")),
    "regions":("Return an integer representing {} of the two bit sets.",
               ("the non-overlapping parts","only the overlap","the combined area including overlap")),
    "agreement":("Place a one in the answer wherever {}. Fill other positions with zeros.",
                 ("the inputs disagree","the inputs agree on one","the inputs do not agree on zero")),
    "zeros":("The result bit must be zero if and only if {}.",("the bits match","at least one bit is zero","neither bit is set")),
}
DEV={
    "lamps":("Each input is a row of lamps with ones for lit lamps. Mark positions lit in {}.",
             ("one row alone","the two rows simultaneously","at least one of the rows")),
    "members":("Return a membership bitset for elements belonging to {}.",
               ("one set exclusively","both sets at once","the union of the sets")),
    "parity":("Add corresponding binary digits without carries. Set a result bit for {}.",
              ("an odd sum","a sum of two","a nonzero sum")),
}
CONFIRM={
    "permissions":("Two bitfields grant permissions. Return the permissions granted by {}.",
                   ("just one of the bitfields","each of the bitfields","one or more bitfields")),
    "wires":("Integers encode parallel wires. Drive an output wire high precisely when {}.",
             ("the input levels differ","both input levels are high","either input level is high, including both")),
    "filter":("Start with positions where one or more bits are on. {} Return the integer mask.",
              ("Exclude positions where both are on.","Keep only positions where both are on.","Keep all those positions.")),
}
SPLITS={"development":DEV,"confirmation":CONFIRM}
FAMILIES={**TRAIN,**DEV,**CONFIRM}
CASES={
    "development":("juniper ivory radish bell", "early","late","lemon apron sand choir","amount","adjustment"),
    "confirmation":("violin harbor maple spindle", "upper","lower","plum glider tassel moor","balance","change"),
}
POLICY="Require more complete bitwise triples and correct expressions in both splits on both backends, with no lost base answers and all arithmetic controls correct. Offline only."


class Task(prior.Task):
    @property
    def prompt(self):
        fn,tail=self.name.split("__")
        family=tail.split("_")[0]
        if family=="arithmetic":
            return super().prompt
        template,conditions=FAMILIES[family]
        rule=template.format(conditions[OPS.index(self.target)])
        return f'def {fn}({self.left}, {self.right}):\n    """{rule}"""\n    return'


def training():
    result=[]
    for i,t in enumerate(prior.groups()["diverse"]):
        fn,suffix=t.name.split("__")
        kind,op=suffix.split("_")[1:]
        result.append(Task(f"{fn}__{list(TRAIN)[i//3]}_{kind}_{op}",t.left,t.right,t.target))
    return result


def evaluation(split):
    nouns,a,b,controls,x,y=CASES[split]
    result={}
    for key in SPLITS[split]:
        result[key]=[Task(f"evaluate_{noun}__{key}_{i}",a+kind,b+kind,op)
                     for noun,kind in zip(nouns.split(),("_mask","_vector")*2,strict=True)
                     for i,op in enumerate(OPS)]
    result["control"]=[Task(f"adjust_{noun}__arithmetic_{i}",x,y,op)
                       for noun in controls.split() for i,op in enumerate(prior.ARITH)]
    return result


def protocol(model):
    banks={"train":training(),"replay":prior.groups()["replay"]}
    for split in SPLITS:
        banks[split]=sum(evaluation(split).values(),[])
    tasks=sum(banks.values(),[])
    if (len(set(FAMILIES))!=22 or len({t.name for t in tasks})!=156 or len({t.prompt for t in tasks})!=156
            or Counter(t.target for t in banks["train"])!=Counter({k:16 for k in OPS})):
        raise ValueError("incorrect coverage")
    with model.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    return dict(model=digest,policy=POLICY,release=False,
                banks={k:[dict(name=t.name,prompt=t.prompt,target=t.target) for t in v] for k,v in banks.items()})


def examples(model,build):
    train=training()
    replay=prior.groups()["replay"]
    selected=[t for i,t in enumerate(train) if i%3==(i//3)%3]
    texts=[]
    for t in train+replay:
        prefix=t.prompt+" "+t.left
        answer=prefix+" "+t.target
        texts.extend((t.prompt,prefix,answer,answer+" "+t.right," "+t.target))
    encoded=batch_encode(build,model,texts)
    records,guards=[],[]
    for t in train+replay:
        prefix=t.prompt+" "+t.left
        answer=prefix+" "+t.target
        ids=encoded[answer]
        if len(encoded[" "+t.target])!=1 or ids!=encoded[prefix]+encoded[" "+t.target]:
            raise ValueError("unexpected operator boundary")
        records.append([len(ids)-1,*ids])
        if t in train and prove(t,dict(line=answer[len(t.prompt):]+" "+t.right,ended=True))["status"]!="correct":
            raise ValueError("unverified expression")
        if t in selected:
            left,right=encoded[prefix],encoded[answer+" "+t.right]
            if left[:-2]!=encoded[t.prompt] or right[:-2]!=ids:
                raise ValueError("bad operand split")
            guards.extend(([len(left)-1,*left],[len(right)-1,*right]))
    return exp.lines(records+guards)


def fit(out,model,build,audit):
    spec=protocol(model)
    text=examples(model,build)
    if not audit and not (out/"protocol.json").exists():
        exp.save(out/"protocol.json",spec)
        with (out/"fit.ids").open("x") as f:
            f.write(text)
    elif spec!=read(out,"protocol") or text!=(out/"fit.ids").read_text():
        raise ValueError("different inputs")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"wide.slie"
        log=subprocess.check_output([build/"slie-fit",model,path,"--sequence-margin","--dual-precision",
                  "--protect-last","44"],input=text,text=True,timeout=600)
        blob=path.read_bytes()
    stats=dict(line.split("\t") for line in log.splitlines())
    if (stats["targets"]!="96" or stats["protected_targets"]!="88" or stats["guarded_targets"]!="88"
            or float(stats["max_protected_logit_drift"])!=0 or not float(stats["min_guard_margin"])>=.99999
            or not 0<=float(stats["training_nll"])<float(stats["initial_nll"])
            or stats["parent_id"]!=exp.BASE or blob[24:56].hex()!=spec["model"]
            or blob[-32:].hex()!=stats["adapter_id"] or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("invalid fit")
    if audit:
        if read(out,"fit")!=stats or (out/"wide.slie").read_bytes()!=blob:
            raise ValueError("different adapter")
    else:
        with (out/"wide.slie").open("xb") as f:
            f.write(blob)
        exp.save(out/"fit.json",stats)
    print(stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",action="store_true")
    fit(**vars(parser.parse_args()))
