"""Enumerate every two-coordinate mask on known small constrained examples."""
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from slie_cpp.internal_debug import _select
from slie_cpp.repair_feasibility import minimum_radius
from slie_cpp.evaluation.checkpoint import canonical


def compare(repairs,guards):
    key = "test"
    net = SimpleNamespace(candidates={key:mx.zeros((1,3))},families={key:"test"})
    avg = mx.array(repairs.mean(axis=0)[None,:])
    energy = mx.array((repairs**2).mean(axis=0)[None,:])
    protected = mx.array((guards**2).mean(axis=0)[None,:])
    chosen,_ = _select(net, [(key,avg,energy,protected,None)],None,2)
    result = []
    for mask in combinations(range(3),2):
        info = minimum_radius(repairs[:,mask],[1,1],guards[:,mask],[0],np.ones(2))
        result.append(dict(mask=mask,chosen=list(mask)==chosen[key].tolist(),**info))
    return result


if __name__=="__main__":
    mx.set_default_device(mx.cpu)
    r = np.array([[2.,2.,1.],[1.,1.,-1.]])
    report = dict(conflict=compare(r,np.ones((1,3))),aligned=compare(r,np.array([[1.,0.,0.]])))
    print(report)
    Path(sys.argv[1]).write_bytes(canonical(report))
