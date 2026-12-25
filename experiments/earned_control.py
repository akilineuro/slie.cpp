"""Deterministic linear margin controls. No model files or training data."""
from pathlib import Path
import json
import numpy as np
from slie_cpp.earned_step import guarded_step, classify
from slie_cpp.replay_step import project_step


def compare():
    # Two responses, two decisions each. Margin variables are independent.
    # The first response needs its second token repaired. The second response
    # has a correct conditional suffix but cannot yet reach it.
    initial = np.array([.25, -.25, -.25, .25], dtype=np.float32)
    lengths = (2, 2)
    steps = [[-.5, .5, 0., 0.], [0., -.5, .5, 0.], [.125, 0., 0., -.5]]
    axes = np.eye(4)
    results = {}
    for method in ("ordinary", "all", "earned"):
        current = initial.copy()
        history = []
        for step in steps:
            proposed = current+step
            info = {}
            if method == "earned":
                current, info = guarded_step(current, proposed, lengths,
                    lambda p: (p,[0]*4), lambda i,r: axes[i])
            elif method == "all":
                delta, info = project_step(step, axes)
                current = (current+delta).astype(np.float32)
            else:
                current = proposed.astype(np.float32)
            history.append(dict(margins=current.tolist(), roles=classify(lengths,current), audit=info))
        results[method] = history
    return results


def rounding():
    def measure(x):
        return [float(x[0])+2*float(x[1])-3+1e-5], [1]
    out, info = guarded_step([1.,1.],[.997,1.001],(1,),measure,
                              lambda i,r:[1.,2.],storage=np.float16)
    return dict(stored=out.tolist(),audit=info)


if __name__ == "__main__":
    result = dict(steps=compare(),rounding=rounding())
    with Path("runs/replay-roles-04/controlled.json").open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
