"""One nonpersistent stress test of the offline step hook on original Qwen."""
from pathlib import Path
import json
import mlx.core as mx
import numpy as np

from experiments.ancestor_trial import MODEL, BUILD, HEADER, tokenize
from scripts.check_backend import QWEN
from slie_cpp.earned_step import mlx_protection
from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_audit import scores
from slie_cpp.internal_debug import load_decoder
from slie_cpp.replay_roles import trace_roles

ROOT = Path("runs/replay-roles-04")


def probe():
    if sha(MODEL) != QWEN:
        raise ValueError("unexpected parent")
    mx.set_default_device(mx.cpu)
    prompts = [f"{h}def {name}(a, b):\n    return" for h in ("",HEADER)
               for name in ("add_two_values","subtract_two_values")]
    answers = [" a + b\n\n"," a - b\n\n"]*2
    seq = []
    for x,y in zip(tokenize(prompts),tokenize([p+a for p,a in zip(prompts,answers,strict=True)]),strict=True):
        if y[:len(x)] != x:
            raise ValueError("token boundary")
        seq.append((x,y[len(x):]))
    evidence = [trace_roles(seq,scores(MODEL,seq,BUILD,serial=s)) for s in (False,True)]
    if evidence[0] != evidence[1]:
        raise ValueError("native disagreement")
    bank = evidence[0]
    print("native",bank,flush=True)
    net,_ = load_decoder(MODEL,ROOT,BUILD)
    # Limit this stress test to the graph's last eligible FFN matrix.
    key = next(k for k in reversed(list(net.families)) if net.families[k]=="ffn")
    params = {key:net.w[key]}
    i = next(i for i,row in enumerate(bank) if row[0]=="earned")
    x,y = seq[i]
    z = np.asarray(net.logits(params,x))
    rival = int(np.argsort(z)[-2])
    if z.argmax() != y[0]:
        raise ValueError("native and debugger disagree on probe target")

    def margin(values):
        logits = net.logits(values,x)
        return logits[y[0]]-logits[rival]

    gap,g = mx.value_and_grad(margin)(params)
    weight = params[key]
    direction = g[key]
    scale = 1.5*gap/mx.sum(direction*direction)
    proposal = {key:weight-scale*direction}
    audit = []
    hook = mlx_protection(net,lambda v:v,seq,bank,audit)
    result = hook(params, proposal, [])
    if sha(MODEL) != QWEN:
        raise ValueError("changed original")
    report = dict(model=QWEN,key=key,roles=bank,audit=audit,initial=float(gap.item()),
                  proposed=float(margin(proposal).item()),final=float(margin(result).item()))
    print(report,flush=True)
    with (ROOT/"stress.json").open("x") as out:
        json.dump(report,out,allow_nan=False)


if __name__ == "__main__":
    probe()
