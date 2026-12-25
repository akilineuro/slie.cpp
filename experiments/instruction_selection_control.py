"""Matched sparse proposal controls. No release, model file or evaluation traffic."""
import json
from pathlib import Path
import numpy as np
import mlx.core as mx

from experiments.instruction_control import Linear
from slie_cpp.profile import SensitivityProfile
from slie_cpp.instruction_objective import paired_step
from slie_cpp.evaluation.engine import sha

ROOT = Path("runs/instruction-selection-04")
IDENTITY = "1"*64
RISK = dict(uniform=(1.,1.,1.),shared=(20.,1.,1.),selective=(1.,20.,1.))
BANK = [([0],[5]),([1],[3]),([2],[4])]


def profile(weights):
    p = SensitivityProfile(IDENTITY,{"output":(6,3)})
    w = np.array(weights,dtype=float)
    p.add({"output":np.r_[np.full(6,w.sum()/6),w]})
    return p


def run(signal,weights,limit,radius,selection):
    net = Linear(signal)
    def verify(i,answer):
        return answer==tuple(BANK[i][1])
    step,report = paired_step(net,BANK,[("earned",),("repair",),("repair",)],1,
        ((1,2),),verify,limit=limit,profile=profile(weights),checkpoint=IDENTITY,
        radius=radius,selection=selection)
    w = {}
    if step is not None:
        key,ids,delta = step
        base = net.w[key]
        w[key] = base.flatten().at[mx.array(ids.astype("i"))].add(mx.array(delta)).reshape(base.shape)
        report["ids"] = ids.tolist()
    report["generated"] = [int(mx.argmax(net.logits(w,x)).item()) for x,_ in BANK]
    if report["accepted"] and report["generated"] != [5,3,4]:
        raise ValueError("invalid success")
    return report


def main():
    mx.set_default_device(mx.cpu)
    spec = dict(signals=[0.,.015,.125,.25,.5,1.],weights=RISK,limits=[4,5,6],radius=8.,
                methods=["target","paired"],source=sha(Path(__file__)))
    ROOT.mkdir()
    with (ROOT/"design.json").open("x") as f:
        json.dump(spec,f,indent=2)
    records = []
    for signal in spec["signals"]:
        for label,weights in RISK.items():
            for limit in spec["limits"]:
                trial = {arm:run(signal,weights,limit,spec["radius"],arm) for arm in spec["methods"]}
                if trial["target"]["coordinates"]!=trial["paired"]["coordinates"]:
                    raise ValueError("unmatched masks")
                records.append(dict(signal=signal,profile=label,limit=limit,**trial))
    with (ROOT/"results.json").open("x") as f:
        json.dump(records,f,indent=2,allow_nan=False)
    for arm in spec["methods"]:
        print(arm,sum(r[arm]["accepted"] for r in records))


if __name__=="__main__":
    main()
