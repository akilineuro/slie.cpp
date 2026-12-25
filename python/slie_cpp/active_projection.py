"""Small dual active-set projection for nearly parallel inequality constraints."""
import numpy as np


def minimum_step(rows, bounds):
    """Project zero onto A x >= b. Reject on unresolved degeneracy or failed KKT tests."""
    a,b = np.asarray(rows,dtype=float), np.asarray(bounds,dtype=float)
    if (a.ndim!=2 or not 1<=len(a)<=1024 or not a.shape[1] or b.shape!=(len(a),)
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("invalid active projection")
    lengths = np.linalg.norm(a,axis=1)
    if not np.isfinite(lengths).all() or np.any((lengths==0)&(b>0)):
        raise ArithmeticError("unusable inequality")
    scale = np.where(lengths>0,lengths,1.)
    normalized = a/scale[:,None]
    rhs = b/scale
    gram = normalized @ normalized.T
    if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
        raise ArithmeticError("nonfinite normalized system")
    tol = 1e-10*float(np.max(np.abs(rhs)))
    dual = np.zeros(len(b))
    active = []
    for step in range(1, 8*len(b)+17):
        if active:
            block = gram[np.ix_(active,active)]
            target = rhs[active]
            try:
                solution = np.linalg.lstsq(block,target,rcond=1e-13)[0]
            except np.linalg.LinAlgError as exc:
                raise ArithmeticError("singular active solve") from exc
            residual = target-block@solution
            if not np.isfinite(residual).all():
                raise ArithmeticError("nonfinite active solve")
            if np.max(abs(residual))>tol:
                # Inconsistent dependent equalities. The residual points
                # along the dual null space until a multiplier reaches zero.
                direction = residual
            elif np.any(solution<0):
                direction = solution-dual[active]
            else:
                dual[active] = solution
                direction = None
            if direction is not None:
                negative = np.flatnonzero(direction<0)
                if not len(negative):
                    raise ArithmeticError("incompatible active inequalities")
                current = dual[active]
                ratios = -current[negative]/direction[negative]
                release = int(negative[ratios.argmin()])
                dual[active] = np.maximum(0.,current+ratios.min()*direction)
                dual[active.pop(release)] = 0.
                continue
        slack = gram@dual-rhs
        if not np.isfinite(slack).all():
            raise ArithmeticError("invalid dual slack")
        worst = int(slack.argmin())
        if slack[worst] >= -tol:
            result = normalized.T@dual
            clearance = a@result-b
            if (not np.isfinite(clearance).all() or np.any(clearance < -2*tol*lengths)
                    or np.any(abs(clearance[active])>2*tol*lengths[active])):
                raise ArithmeticError("failed projection certificate")
            return result,dict(solver="active",constraints=len(b),iterations=step,
                               active=int(np.count_nonzero(dual)),
                               min_clearance=float(clearance.min()))
        if worst in active:
            raise ArithmeticError("unresolved active constraint")
        active.append(worst)
    raise ArithmeticError("active projection did not converge")
