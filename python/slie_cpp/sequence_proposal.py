"""Offline matched first-error proposals on verified teacher traces."""
import numpy as np

from .halfspaces import project_rows
from .replay_roles import roles


def decisions(seq, bank, offset):
    """Protect every reached prefix. Only new-skill rows supply repair objectives."""
    if not 0 <= offset < len(seq):
        raise ValueError("invalid new skill boundary")
    repairs, guards = [], []
    for i, ((x,y), labels) in enumerate(zip(seq,bank,strict=True)):
        if (not x or not y or len(y)!=len(labels)
                or tuple(labels)!=roles(label!="repair" for label in labels)):
            raise ValueError("invalid training trace")
        for j,label in enumerate(labels):
            row = dict(x=list(x)+list(y[:j]),target=y[j],repair=label=="repair")
            if label=="earned":
                guards.append(dict(row,guard="confidence"))
            else:
                if i>=offset:
                    repairs.append(row)
                break
    return repairs,guards


def select(net, repairs, limit, *, coordinate_score=None):
    """Select one graph projection, then its strongest shared coordinates."""
    import mlx.core as mx
    from .gradient_geometry import dot_by_matrix, margin_factors

    if not repairs or type(limit) is not int or limit < 1:
        raise ValueError("missing repair or coordinate budget")
    energy = None
    for row in repairs:
        parts = margin_factors(net,row)
        values = np.maximum(dot_by_matrix(parts,parts),0.)
        if not np.isfinite(values.sum()) or values.sum() == 0:
            raise ArithmeticError("no usable sensitivity")
        if energy is None:
            keys = tuple(parts)
            energy = np.zeros_like(values)
        if tuple(parts)!=keys:
            raise ValueError("graph changed")
        energy += values/values.sum()
        del parts
    key = keys[int(energy.argmax())]
    strength = np.zeros(net.w[key].size,dtype=float)
    for row in repairs:
        x,y = margin_factors(net,row,keys={key})[key]
        squared = np.asarray(mx.square(y.T @ x)).reshape(-1)
        total = squared.sum(dtype=float)
        if not np.isfinite(total) or total<=0:
            raise ArithmeticError("invalid projection sensitivity")
        strength += squared/total
    if coordinate_score is not None:
        strength = coordinate_score(key,strength)
    count = min(limit,np.count_nonzero(strength))
    ids = np.sort(np.argsort(-strength,kind="stable")[:count])
    return key,ids,dict(candidates=len(keys),share=float(energy.max()/len(repairs)),
                        coverage=float(strength[ids].sum()/len(repairs)))


def linear_system(net, key, ids, rows):
    from .gradient_geometry import gather, margin_factors
    matrix, bounds = [], []
    for row in rows:
        parts = margin_factors(net,row,keys={key})
        matrix.append(gather(parts,{key:ids}))
        if row["repair"]:
            margin = float(net.margin({},row).item())
            bounds.append(1.5-margin)
        else:
            # Ask for the same confidence buffer as the debugger on earned decisions.
            from .internal_debug import guard_goals
            base = float(net.margin({},row).item())
            bounds.append(float(guard_goals([row],np.array([base]))[0])-base)
    return np.asarray(matrix),np.asarray(bounds)


def propose(matrix, bounds):
    move,diagnostics = project_rows(np.zeros(matrix.shape[1]),matrix,bounds)
    result = move.astype(np.float32)
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite proposal")
    diagnostics["norm"] = float(np.linalg.norm(result))
    return result, diagnostics
