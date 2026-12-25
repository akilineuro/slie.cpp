"""Small exact decoder graphs for exercise of the offline pair proposal."""
from types import SimpleNamespace
from pathlib import Path
import json

import mlx.core as mx
import numpy as np

from slie_cpp.instruction_objective import paired_step
from slie_cpp.sequence_proposal import decisions,linear_system,propose,select
from slie_cpp.internal_debug import Decoder


class Linear:
    context = 32
    margin = Decoder.margin

    def __init__(self, signal):
        self.signal = signal
        self.w = {"token_embd.weight":mx.zeros((6,3)),
                  "output":mx.array([[-8.,0.,0.]]*3 + [[2.,0.,0.],[0.,0.,0.],[3.,0.,4.]])}
        self.graph = SimpleNamespace(nodes=[SimpleNamespace(
            family="ffn",inputs=["x"],tensors=["output"],width=6)])

    def logits(self, changes, tokens, observe=None, *, _projection_offsets=None):
        feature = ([-0.25,0.,1.] if tokens[0]==0 else
                   [1.,self.signal*(1 if tokens[0]==1 else -1),0.])
        x = mx.broadcast_to(mx.array(feature),(1,len(tokens),3))
        if observe:
            observe(SimpleNamespace(name="x"),x)
        z = x @ changes.get("output",self.w["output"]).T
        if _projection_offsets:
            z = z + _projection_offsets["output"]
        return z[0,-1]


def trial(signal):
    net = Linear(signal)
    seq = [([0],[5]),([1],[3]),([2],[4])]
    bank = [("earned",),("repair",),("repair",)]
    def verify(i,y):
        return y==tuple(seq[i][1])
    def evaluate(step):
        w = {}
        if step is not None:
            key,ids,delta = step
            base = net.w[key]
            w[key] = base.flatten().at[mx.array(ids.astype("i"))].add(mx.array(delta)).reshape(base.shape)
        return [int(mx.argmax(net.logits(w,x)).item()) for x,y in seq]
    repairs,guards = decisions(seq,bank,1)
    key,ids,_ = select(net,repairs,18)
    delta,_ = propose(*linear_system(net,key,ids,repairs+guards))
    proposal,report = paired_step(net,seq,bank,1,((1,2),),verify,limit=18)
    return dict(parent=evaluate(None),ordinary=evaluate((key,ids,delta)),
                paired=evaluate(proposal),targets=[5,3,4],report=report)


if __name__=="__main__":
    mx.set_default_device(mx.cpu)
    report = {str(s):trial(s) for s in (0.125,0.)}
    print(report,flush=True)
    with Path("runs/instruction-objective-04/controls.json").open("x") as out:
        json.dump(report,out,allow_nan=False,indent=2)
