"""Offline local geometry of repair floors under fixed guard responses."""
import numpy as np

from .halfspaces import project_rows


def _two_floors(rows, bounds):
    """Project zero onto two half spaces without iterative sweeps near opposition."""
    lengths = np.linalg.norm(rows,axis=1)
    unit = rows / np.where(lengths>0,lengths,1.)[:,None]
    required = bounds / np.where(lengths>0,lengths,1.)
    if np.all(required<=0):
        return np.zeros(rows.shape[1])
    for i in (0,1):
        point = max(0.,required[i])*unit[i]
        if unit[1-i]@point >= required[1-i]:
            return point
    # Both constraints bind. Avoid squaring the condition number in a Gram solve.
    point,_,rank,_ = np.linalg.lstsq(unit,required,rcond=1e-12)
    if rank<2:
        raise ArithmeticError("dependent active constraints")
    return point


def minimum_radius(repairs, lifts, guards, changes, scale):
    """Minimum sensitivity-weighted length. Return aggregate evidence only."""
    report,_ = _solve(repairs,lifts,guards,changes,scale)
    return report


def _solve(repairs, lifts, guards, changes, scale):
    a,b,g,h,s = (np.asarray(x,dtype=float) for x in (repairs,lifts,guards,changes,scale))
    if (s.ndim!=1 or not len(s) or not np.all(s>0) or a.ndim!=2 or g.ndim!=2
            or not len(a) or a.shape[1:]!=s.shape or g.shape[1:]!=s.shape
            or b.shape!=(len(a),) or h.shape!=(len(g),)
            or not all(np.isfinite(x).all() for x in (a,b,g,h,s))):
        raise ValueError("invalid repair geometry")
    a,g = a*s,g*s
    if not np.isfinite(a).all() or not np.isfinite(g).all():
        raise ArithmeticError("invalid scaled rows")
    # The least-norm guard solution is perpendicular to every remaining direction.
    u,d,v = np.linalg.svd(g,full_matrices=False)
    rank = int(np.count_nonzero(d>1e-10*d.max(initial=0)))
    basis = v[:rank]
    origin = ((h@u[:,:rank])/d[:rank])@basis
    if not np.allclose(g@origin,h,atol=1e-8,rtol=1e-8):
        return dict(status="inconsistent_guards",rank=rank),None
    free = a-(a@basis.T)@basis
    fixed = np.linalg.norm(free,axis=1)<=1e-10*np.linalg.norm(a,axis=1)
    residual = b-a@origin
    if np.any(fixed & (residual>1e-8)):
        return dict(status="blocked_direction",rank=rank),None
    free[fixed] = 0
    residual[fixed] = 0
    try:
        if len(free)==2:
            extra = _two_floors(free,residual)
        else:
            extra,_ = project_rows(np.zeros_like(s),free,residual)
    except ArithmeticError:
        return dict(status="unresolved",rank=rank),None
    point = origin+extra
    norm = np.linalg.norm(point)
    if (not np.isfinite(norm) or not np.allclose(g@point,h,atol=1e-7,rtol=1e-7)
            or not np.all(a@point>=b-1e-7)):
        return dict(status="unresolved",rank=rank),None
    return dict(status="feasible",rank=rank,radius=float(norm),
                guard_radius=float(np.linalg.norm(origin)),
                max_guard_error=float(np.abs(g@point-h).max(initial=0))),point*s


def bounded_preview(repairs, lifts, guards, scale, cap):
    """Limit a homogeneous-guard proposal in weighted units before native replay."""
    if type(cap) not in (int,float) or not np.isfinite(cap) or cap<=0:
        raise ValueError("invalid preview radius")
    report,delta = _solve(repairs,lifts,guards,np.zeros(len(guards)),scale)
    if delta is None or report["radius"]<=0:
        raise ArithmeticError("no verified nonzero local solution")
    fraction = min(1.,cap*(1.-1e-6)/report["radius"])
    trial = (delta*fraction).astype(np.float32).astype(float)
    length = np.linalg.norm(trial/scale)
    drift = np.max(np.abs(np.asarray(guards)@trial),initial=0.)
    clearance = np.min(np.asarray(repairs)@trial - fraction*np.asarray(lifts))
    if not (0<length<=cap and drift<=1e-5 and clearance>=-1e-5):
        raise ArithmeticError("preview failed FP32 bounds")
    return trial,dict(report, fraction=float(fraction), length=float(length),
                      max_guard_error=float(drift), scaled_clearance=float(clearance))
