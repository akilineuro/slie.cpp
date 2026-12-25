"""Exhaustive active-face reference for small guard-aware mask comparisons."""
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import mlx.core as mx
import numpy as np

from slie_cpp.coordinate_selection import select_coordinates
from slie_cpp.evaluation.checkpoint import canonical
from slie_cpp.internal_debug import _select


def oracle(a,b,g,h,s,ids):
    # The nearest feasible point minimizes norm on its binding constraints.
    a,g = a[:,ids]*s[list(ids)],g[:,ids]*s[list(ids)]
    best = np.inf
    for flags in product((False,True),repeat=len(b)):
        active = list(flags)
        mat = np.vstack((g,a[active]))
        targets = np.r_[h,b[active]]
        point = np.linalg.lstsq(mat,targets,rcond=1e-12)[0]
        if np.max(np.abs(g@point-h))<=1e-8 and np.all(a@point>=b-1e-8):
            best = min(best,float(np.linalg.norm(point)))
    return best if np.isfinite(best) else None


def control(a,g,half,quota):
    net = SimpleNamespace(candidates={},families={})
    stats = []
    for i in range(2):
        key = str(i)
        net.candidates[key] = mx.zeros((1,half))
        net.families[key] = key
        x = a[:,i*half:(i+1)*half]
        y = g[:,i*half:(i+1)*half]
        stats.append((key,mx.array(x.mean(axis=0)[None,:]),
                      mx.array((x*x).mean(axis=0)[None,:]),mx.array((y*y).mean(axis=0)[None,:]),None))
    chosen,_ = _select(net,stats,None,quota)
    return np.r_[chosen["0"],half+chosen["1"]]


def trial(seed,large=False):
    rng = np.random.default_rng(seed)
    half,quota,n,m = (2048,1024,6,30) if large else (4,2,2,1)
    a = rng.normal(size=(n,2*half))
    if seed%2:
        a[1] = -a[0]+.25*a[1]
    g = rng.normal(size=(m,2*half))
    h = rng.normal(size=m)*.1 if seed%4>=2 else np.zeros(m)
    b = rng.uniform(.5,2,size=n)
    scale = rng.uniform(.25,1,size=2*half)
    blocks = np.repeat([0,1],half)
    old = control(a,g,half,quota)
    start = time.perf_counter()
    ids,report = select_coordinates(a,b,g,h,scale,blocks,old)
    elapsed = time.perf_counter()-start
    if not np.array_equal(np.bincount(blocks[ids]),[quota,quota]):
        raise AssertionError("budget mismatch")
    if large:
        return dict(seed=seed,seconds=elapsed,report=report)
    masks = [l+r for l in combinations(range(half),quota)
             for r in combinations(range(half,2*half),quota)]
    costs = {mask:oracle(a,b,g,h,scale,mask) for mask in masks}
    best = min(v for v in costs.values() if v is not None)
    before,after = costs[tuple(old)],costs[tuple(ids)]
    for value,key in ((before,"baseline"),(after,"selected")):
        if report[key]["status"]!="feasible" or value is None or not np.isclose(
                value,report[key]["radius"],rtol=1e-6,atol=1e-8):
            raise AssertionError((seed,value,key,report))
    if after>before+1e-8:
        raise AssertionError("regressed")
    return dict(seed=seed,before=before,after=after,best=best,changed=report["changed"])


def run(root):
    mx.set_default_device(mx.cpu)
    spec = dict(seeds=list(range(48)),large=101,quota=2,blocks=2,per_block=4,
                rule="Report all seeds, exact optima, improvement and worst ratio. No tuning.")
    path = root/"design.json"
    if path.exists() and path.read_bytes()!=canonical(spec):
        raise ValueError("design changed")
    path.write_bytes(canonical(spec))
    rows = [trial(seed) for seed in spec["seeds"]]
    large = trial(spec["large"],True)
    summary = dict(improved=sum(r["changed"] for r in rows))
    for key in ("before","after"):
        ratios = np.array([r[key]/r["best"] for r in rows])
        summary[key] = dict(optimal=int(np.sum(ratios<=1+1e-6)),
                            median=float(np.median(ratios)),worst=float(np.max(ratios)))
    (root/"results.json").write_bytes(canonical(dict(rows=rows,large=large,summary=summary)))
    print(summary,large)


if __name__=="__main__":
    run(Path(sys.argv[1]))
