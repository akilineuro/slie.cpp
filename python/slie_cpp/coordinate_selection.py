"""Offline guard-aware thinning of approved sparse coordinate pools."""
import numpy as np

from .repair_feasibility import minimum_radius


def _thin(matrix, rhs, blocks, quotas):
    """Estimate deletion costs with a regularized equality approximation."""
    keep = np.arange(matrix.shape[1])
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norms).all():
        raise ValueError("invalid row scale")
    divisors = np.where(norms > 0, norms, 1.)
    matrix = matrix / divisors[:, None]
    rhs = rhs / divisors
    rounds = 0
    while len(keep) > sum(quotas):
        active = matrix[:, keep]
        gram = active @ active.T
        gram.flat[::len(gram)+1] += 1e-8
        # Sherman-Morrison cost of removing one column from the regularized
        # system. Refresh after each small deletion batch on large pools.
        inverse_times_columns = np.linalg.solve(gram, active)
        projection = rhs @ inverse_times_columns
        leverage = np.sum(active * inverse_times_columns, axis=0)
        penalty = projection**2 / np.maximum(1. - leverage, 1e-12)
        if not np.isfinite(penalty).all():
            raise ArithmeticError("invalid coordinate penalty")
        remove = np.zeros(len(keep), dtype=bool)
        for group, quota in enumerate(quotas):
            local = np.flatnonzero(blocks[keep] == group)
            excess = len(local) - quota
            if excess:
                count = 1 if excess <= 16 else (excess + 3)//4
                remove[local[np.argsort(penalty[local], kind="stable")[:count]]] = True
        keep = keep[~remove]
        rounds += 1
    return keep, rounds


def select_coordinates(repairs, lifts, guards, changes, scale, blocks, baseline):
    """Return pool indices and diagnostics, never an edit.

    Each distinct block keeps its baseline count. Supply a common sensitivity
    scale across the pool so radius comparisons use the same metric.
    """
    a,b,g,h,s = (np.asarray(x,dtype=float) for x in (repairs,lifts,guards,changes,scale))
    labels = np.asarray(blocks)
    old = np.asarray(baseline)
    if (s.ndim!=1 or not len(s) or np.any(s<=0)
            or a.ndim!=2 or not len(a) or g.ndim!=2
            or a.shape[1:]!=s.shape or g.shape[1:]!=s.shape
            or b.shape!=(len(a),) or h.shape!=(len(g),)
            or not all(np.isfinite(x).all() for x in (a,b,g,h,s))
            or labels.shape!=s.shape or labels.dtype.kind not in "iu" or labels.min()<0
            or old.ndim!=1 or old.dtype.kind not in "iu" or not len(old)
            or old.min()<0 or old.max()>=len(s) or len(np.unique(old))!=len(old)):
        raise ValueError("invalid coordinate pool")
    _,block = np.unique(labels,return_inverse=True)
    quotas = np.bincount(block[old],minlength=int(block.max())+1)
    if not np.all(quotas):
        raise ValueError("unbudgeted block")
    old = np.sort(old)
    proposal,rounds = _thin(np.vstack((a,g))*s,np.r_[b,h],block,quotas)
    if not np.array_equal(np.bincount(block[proposal]),quotas):
        raise ArithmeticError("changed per-block budget")

    def check(ids):
        return minimum_radius(a[:,ids],b,g[:,ids],h,s[ids])

    prior = check(old)
    trial = prior if np.array_equal(old,proposal) else check(proposal)
    # Never rank an unresolved baseline as infeasible.
    accept = trial["status"]=="feasible" and (
        prior["status"] in ("blocked_direction","inconsistent_guards") or
        (prior["status"]=="feasible" and trial["radius"] < prior["radius"]*(1.-1e-8)))
    choice = proposal if accept else old
    return choice,dict(baseline=prior,proposal=trial,changed=accept,rounds=rounds,
                       selected=trial if accept else prior)
