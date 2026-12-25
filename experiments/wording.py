"""Fixed-size comparison of operator training with one versus four wording families."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import contract_probe as probe

exp,read = probe.exp,probe.read
TRAIN = {
    "column": ("Read the integers column by column. Set the result bit if {}.",
               ("the two digits differ","both digits are one","either digit is one or both are")),
    "logic": ("Combine the two integers using bitwise {}.",
              ("exclusive OR","AND","inclusive OR")),
    "clear": ("Begin with all bits set. Clear an output bit wherever {}. Return the integer.",
              ("the input bits agree","at least one input bit is zero","both input bits are zero")),
    "sets": ("Treat each integer as a set of bit positions. Return the mask of their {}.",
             ("symmetric difference","intersection","union")),
}
TEST = {
    "count": ("For every bit position, count the ones across the pair. Return a mask marking counts {}.",
              ("equal to one","equal to two","greater than zero")),
    "switch": ("Each integer records switches that are on. Return an integer showing switches on in {}.",
               ("exactly one record","both records","at least one record")),
    "table": ("Return an integer. For bit pairs 00, 01, 10, 11 respectively, use output bits {}.",
              ("0, 1, 1, 0","0, 0, 0, 1","0, 1, 1, 1")),
}
OPS = tuple(probe.OPS.values())
ARITH = {"+":"sum","*":"product","-":"difference in argument order"}
NOUNS = "sorrel kiln trumpet heather opal willow tinsel compass".split()


class Task(probe.matched.Neutral):
    @property
    def prompt(self):
        fn,family = self.name.split("__")
        key = family.split("_",1)[0]
        if key.startswith("arithmetic"):
            rule = f"Return the {ARITH[self.target]} of the two integers."
        else:
            sentence,variants = {**TRAIN,**TEST}[key]
            rule = sentence.format(variants[OPS.index(self.target)])
        return f'def {fn}({self.left}, {self.right}):\n    """{rule}"""\n    return'


def groups():
    single = probe.matched.tasks()
    diverse = []
    for i,t in enumerate(single):
        # Rotate families within each argument type. Each signature keeps all three contracts.
        family = list(TRAIN)[(i//6 + (i//3)%2)%4]
        fn,suffix = t.name.split("__")
        diverse.append(Task(fn+"__"+family+"_"+suffix,t.left,t.right,t.target))
    result = dict(single=single,diverse=diverse)
    for key in TEST:
        result[key] = [Task(f"resolve_{noun}__{key}_{op}",f"alpha_{kind}",f"beta_{kind}",symbol)
                       for i,noun in enumerate(NOUNS) for kind in [("mask","vector")[i%2]]
                       for op,symbol in probe.OPS.items()]
    for split,words,args in (("replay","dune flax nutmeg spruce",("units","offset")),
                              ("control","linen acorn thimble robin",("quantity","delta"))):
        result[split] = [Task(f"measure_{word}__arithmetic_{split}_{i}",*args,symbol)
                         for word in words.split() for i,symbol in enumerate(ARITH)]
    return result


def records(model,build):
    texts = [" "+op for op in (*OPS,*ARITH)]
    for batch in groups().values():
        for t in batch:
            left = t.prompt+" "+t.left
            texts.extend((t.prompt,left,left+" "+t.target))
    tokens = probe.batch_encode(build,model,texts)
    watched = {}
    for symbol in (*OPS,*ARITH):
        watched[symbol], = tokens[" "+symbol]
    if len(set(watched.values()))!=6:
        raise ValueError("operator token collision")
    rows = []
    for label,tasks in groups().items():
        for t in tasks:
            start = tokens[t.prompt]
            left = t.prompt+" "+t.left
            prefix = tokens[left]
            ids = tokens[left+" "+t.target]
            if prefix[:len(start)]!=start or ids!=prefix+[watched[t.target]]:
                raise ValueError("unstable prefix")
            rows.append(dict(name=t.name,bank=label,prompt=t.prompt,prompt_tokens=len(start),
                             ids=ids,first=len(prefix),target=t.target))
    return dict(rows=rows,watched=watched,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--audit",action="store_true")
    a=parser.parse_args()
    probe.capture_rows(a.source,a.out,a.model,a.build,a.audit,lambda:records(a.model,a.build))
