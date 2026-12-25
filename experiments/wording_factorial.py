"""Cross operation verbs, source preposition and stride instructions on matched prompts."""
from pathlib import Path
import sys
import json
import os

import selective_retry as prior
from selective_retry import r,transfer,check,ROOT,fit,PREFIX
from slie_cpp import range_checks,slice_checks

SOURCE = Path("runs/selective-retry-01")
MASKS = range(8)


def variant(task,mask):
    check(type(mask) is int and mask in MASKS,"mask")
    mode,step,left,right,text = task
    verb,target = {"head":("Keep","Retain"),"drop":("Remove","Skip")}[mode]
    positions = f"0, {step}, {step*2}, ..."
    sentence = f"From the resulting list take positions {positions} using Python slicing."
    changes = [(f"# {verb} the",f"# {target} the"),(" values of "," values from "),
               (sentence,f"Use list slicing to take offsets {positions} of this intermediate list.")]
    for bit,(old,new) in enumerate(changes):
        check(text.count(old)==1,"unexpected template")
        if mask & (1<<bit):
            text = text.replace(old,new)
    return [mode,step,left,right,text]


def setup():
    old = r.read(SOURCE/"plan.json")
    for path,digest in old["inputs"].items():
        check(r.t.digest(path)==digest,"input drift "+path)
    originals = list(prior.tasks())
    check(originals==old["tasks"],"originals")
    tasks = [variant(t,mask) for mask in MASKS for t in originals]
    prefix = old["prefix"]
    check(len({t[-1] for t in tasks})==512,"overlap")
    head, = r.encode([prefix])
    lengths = []
    for start in range(0,len(tasks),32):
        for ids in r.encode([prefix+t[-1] for t in tasks[start:start+32]]):
            check(ids[:PREFIX]==head and PREFIX<len(ids)<=PREFIX+96,"boundary")
            lengths.append(len(ids))
    check(len(lengths)==512 and lengths[:64]==old["lengths"],"lengths")
    paths = dict(contrast=ROOT/"contrast.slie",parent=fit.base.PARENT)
    files = [__file__,prior.__file__,transfer.__file__,slice_checks.__file__,range_checks.__file__,
             SOURCE/"plan.json",os.environ["SLIE_LIBRARY"],*paths.values(),r.MODEL,
             *(SOURCE/f"{fmt}-0.json" for fmt in old["formats"])]
    return dict(tasks=tasks,lengths=lengths,prefix=prefix,formats=["fp32","int8","int4"],
                inputs={str(p):r.t.digest(p) for p in files}),paths


if __name__=="__main__":
    spec,paths = setup()
    transfer.generate(Path(sys.argv[1]),spec,paths)
