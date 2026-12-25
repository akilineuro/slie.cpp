"""Single in-memory Qwen diagnostic for full-width correction storage."""
import json
from pathlib import Path
import resource
import time

import mlx.core as mx
import numpy as np

from experiments.earned_probe import BUILD, HEADER, MODEL, QWEN, sha, tokenize
from slie_cpp.earned_step import mlx_protection
from slie_cpp.guard_audit import scores
from slie_cpp.internal_debug import load_decoder
from slie_cpp.replay_roles import trace_roles

ROOT = Path("runs/streamed-joint-04")


def write(name, value):
    with (ROOT/name).open("x") as output:
        json.dump(value,output,indent=2,allow_nan=False)


def first_repair(bank):
    return next(((i,row.index("repair")) for i,row in enumerate(bank)
                 if "repair" in row), None)


def run():
    mx.set_default_device(mx.cpu)
    if sha(MODEL) != QWEN:
        raise ValueError("unexpected checkpoint")
    cases = [("def sum_inputs(x, y):\n    return"," x + y\n\n"),
             ("def subtract_inputs(x, y):\n    return"," x - y\n\n"),
             ("# nalo(4, 6) = 24 and nalo(9, 3) = 27\ndef nalo(x, y):\n    return"," x * y\n\n")]
    budget = 128 << 20
    files = [Path(__file__)] + [Path("python/slie_cpp")/(name+".py")
        for name in ("planner","earned_step","streamed_joint","halfspaces")]
    write("design.json",dict(cases=cases,header=HEADER,parent=QWEN,budget=budget,
          sources={str(p):sha(p) for p in files},purpose="one memory diagnostic, no retry or export"))
    seq = []
    for h in ("",HEADER):
        for p,a in cases:
            x,y = tokenize([h+p,h+p+a])
            if y[:len(x)] != x:
                raise ValueError("unstable boundary")
            seq.append((x,y[len(x):]))
    bank = trace_roles(seq,scores(MODEL,seq,BUILD))
    if bank != trace_roles(seq,scores(MODEL,seq,BUILD,serial=True)):
        raise ValueError("native disagreement")
    print(bank,flush=True)
    repair = first_repair(bank)
    if repair is None:
        write("qwen.json",dict(design=sha(ROOT/"design.json"),bank=bank,
                               status="no_repair",unchanged=sha(MODEL)==QWEN))
        return
    net,_ = load_decoder(MODEL,ROOT,BUILD)
    key = next(k for k in reversed(list(net.families)) if net.families[k]=="ffn")
    params = {key:net.w[key]}
    # Stress one full graph-selected matrix with a single fixed proposal.
    i,j = repair
    x,y = seq[i]
    target = y[j]

    def margin(values):
        z = net.logits(values,x+y[:j])
        return z[target]-mx.max(mx.where(mx.arange(z.size)==target,-mx.inf,z))

    gap,g = mx.value_and_grad(margin)(params)
    if gap.item() >= 0:
        raise ValueError("debugger disagreement")
    direction = g[key]
    proposal = {key:params[key] - (1.5*gap/mx.sum(direction*direction))*direction}
    mx.eval(proposal)
    audit = []
    hook = mlx_protection(net,lambda v:v,seq,bank,audit,max_bytes=budget)
    start = time.monotonic()
    result = hook(params,proposal,[])
    duration = time.monotonic()-start
    unchanged = np.array_equal(np.asarray(result[key]),np.asarray(params[key]))
    if (sha(MODEL)!=QWEN or not audit[0]["accepted"] and not unchanged
            or any(sha(p)!=json.loads((ROOT/"design.json").read_text())["sources"][str(p)]
                   for p in files)):
        raise ValueError("identity or fallback failure")
    report = dict(design=sha(ROOT/"design.json"),key=key,coordinates=params[key].size,
                  bank=bank,repair=[i,j],audit=audit[0],unchanged=unchanged,
                  seconds=duration,process_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write("qwen.json",report)
    print(report["audit"].get("restoration"),duration,flush=True)


if __name__ == "__main__":
    run()
