"""Single offline paired proposal on Python whitespace examples."""
import json
from pathlib import Path
import subprocess
import tempfile

import mlx.core as mx
import numpy as np

from experiments.ancestor_trial import HEADER, MODEL, BUILD, tokenize
from experiments.growth_scope import measure
from scripts.check_backend import QWEN
from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_audit import scores
from slie_cpp.instruction_objective import paired_step
from slie_cpp.replay_roles import trace_roles
from slie_cpp.sequence_proposal import decisions,select,linear_system,propose
from slie_cpp.internal_debug import load_decoder

ROOT = Path("runs/instruction-objective-04/trim")
OPS = (str.lstrip,str.rstrip)


def cases():
    rows = []
    for kind,name,arg,text in (("training","scrub","text","  red  "),
                               ("new","clean","item","   green "),
                               ("new","polish","line"," blue   "),
                               ("wording","adjust","value","  violet "),
                               ("wording","tidy","label"," amber  ")):
        for op in OPS:
            comment = (f"# {name}({text!r}) == {op(text)!r}" if kind!="wording" else
                       f"# Input {text!r} should become {op(text)!r}.")
            rows.append((kind,name,comment+f"\ndef {name}({arg}):\n    return",
                         f" {arg}.{op.__name__}()"))
    for fn,method in (("strip_both","strip"),("upper_text","upper"),("lower_text","lower"),
                      ("title_case","title"),("split_words","split"),("swap_case","swapcase")):
        rows.append(("retention",fn,f"def {fn}(text):\n    return",f" text.{method}()"))
    if len(set(p for _,_,p,_ in rows))!=len(rows):
        raise ValueError("overlap")
    return rows


def save(name,value):
    with (ROOT/(name+".json")).open("x") as out:
        json.dump(value,out,allow_nan=False,indent=2)


def score(name,model,digest,rows):
    if sha(model)!=digest:
        raise ValueError("changed model")
    record = dict(model=digest,design=sha(ROOT/"design.json"))
    for mode in ("plain","cached","header"):
        streams = measure(model,rows,mode)
        if mode=="header":
            if streams!=record["cached"]["streams"]:
                raise ValueError("shared prefix disagreement")
            continue
        passed = []
        for (_,_,_,expected),stream in zip(rows,streams,strict=True):
            line,sep,_ = b"".join(bytes.fromhex(t[1]) for t in stream).partition(b"\n")
            passed.append(bool(sep or stream[-1][-1]=="stop") and line==expected.encode())
        record[mode] = dict(passed=passed,streams=streams)
        print(name,mode,passed,flush=True)
    if sha(model)!=digest:
        raise ValueError("changed model")
    save(name,record)


def training(rows):
    if len(rows)!=2 or any(kind!="training" for kind,_,_,_ in rows):
        raise ValueError("training boundary")
    seq = []
    operations = {}
    for h in ("",HEADER):
        for (_,_,p,a),op in zip(rows,OPS,strict=True):
            x,y = tokenize([h+p,h+p+a+"\n\n"])
            if y[:len(x)]!=x:
                raise ValueError("unstable boundary")
            seq.append((x,y[len(x):]))
            operations[tuple(y[len(x):])] = op
    def verify(i,y):
        # Independent references operate on different strings than the example.
        samples = [(" left  ","left  "," left"),("\tX  ","X  ","\tX"),(" Y\t","Y\t"," Y")]
        return all(operations[y](s)==(a if i%2==0 else b) for s,a,b in samples)
    return seq,verify


def export(name,step,net):
    key,ids,delta = step
    edit = np.zeros(net.w[key].size,dtype="<f4")
    edit[ids] = delta
    path = ROOT/(name+".gguf")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        edit.tofile(Path(tmp)/(key+".bin"))
        digest = subprocess.check_output([BUILD/"slie-attention-weights",MODEL,tmp,path,
                                           "--internal"],text=True).strip()
    return path,digest


def run():
    mx.set_default_device(mx.cpu)
    if sha(MODEL)!=QWEN:
        raise ValueError("wrong model")
    rows = cases()
    seq,verify = training(rows[:2])
    ROOT.mkdir()
    save("design",dict(rows=rows,parent=QWEN,header=HEADER,limit=16384,
        trial=sha(Path(__file__)),objective=sha(Path("python/slie_cpp/instruction_objective.py")),
        method="One ordinary and one paired proposal with the same first errors, guards, and coordinate budget. No retry, release, or test-guided selection. Compare exact greedy lines including stop, paired new names and wording and individual retention in both modes."))
    raw = scores(MODEL,seq,BUILD)
    bank = trace_roles(seq,raw)
    if bank!=trace_roles(seq,scores(MODEL,seq,BUILD,serial=True)):
        raise ValueError("native disagreement")
    save("roles",bank)
    print(bank,flush=True)
    repairs,guards = decisions(seq,bank,0)
    if not repairs or not guards:
        save("deferred",dict(reason="missing repair or earned prefix"))
        score("original",MODEL,QWEN,rows)
        return
    net,_ = load_decoder(MODEL,ROOT,BUILD)
    key,ids,ranking = select(net,repairs,16384)
    outputs = []
    a,b = linear_system(net,key,ids,repairs+guards)
    try:
        delta,info = propose(a,b)
    except ArithmeticError as error:
        save("ordinary-fit",dict(reason=str(error),key=key))
    else:
        save("ordinary-fit",dict(key=key,ranking=ranking,solve=info))
        outputs.append(("ordinary",*export("ordinary",(key,ids,delta),net)))
    step,report = paired_step(net,seq,bank,0,((0,1),(2,3)),verify)
    save("paired-fit",report)
    print(report.get("reason","accepted"),flush=True)
    if step is not None:
        if step[0]!=key or not np.array_equal(step[1],ids):
            raise ValueError("unmatched masks")
        outputs.append(("paired",*export("paired",step,net)))
    del net
    for name,path,digest in [("original",MODEL,QWEN)]+outputs:
        score(name,path,digest,rows)
    if sha(MODEL)!=QWEN:
        raise ValueError("parent changed")


if __name__=="__main__":
    run()
