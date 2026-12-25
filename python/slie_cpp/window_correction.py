"""Offline, bounded correction of native first divergences on approved planning inputs."""
from dataclasses import dataclass, field
import math

from .guard_audit import scores
from .sequence_targets import pieces
from .window_preview import compare, validate


@dataclass(frozen=True)
class Conflict:
    mode: str
    index: int
    position: int
    kind: str
    prefix: tuple = field(repr=False)
    target: int = field(repr=False)
    rival: int = field(repr=False)
    deficit: float
    parent_lead: float

    @property
    def lift(self):
        return self.deficit + self.parent_lead


def select(conflicts, limit):
    """Prioritize content inside a response. Spend at most one slot per prefix."""
    if type(limit) is not int or not 1 <= limit <= 32:
        raise ValueError("invalid correction budget")
    priority = {"interior":0, "opening":1, "termination":2}
    unique = {}
    for row in conflicts:
        if not all(math.isfinite(x) and x>=0 for x in (row.deficit,row.parent_lead,row.lift)):
            raise ValueError("invalid native gap")
        prev = unique.get(row.prefix)
        if prev and prev.target!=row.target:
            raise ValueError("conflicting protection targets")
        if prev is None or row.deficit>prev.deficit:
            unique[row.prefix] = row
    return sorted(unique.values(),key=lambda r:(priority[r.kind],-r.deficit,r.mode,r.index))[:limit]


def locate(parent, build, windows, payload, authorize, *, captures=None):
    """Measure the target/rival logit gap with unchanged sequence length and schedule."""
    binding = validate(windows)
    def check():
        if authorize() is False or validate(windows)!=binding:
            raise PermissionError("stale planning consent")

    conflicts = []
    report = {}
    for serial in (False,True):
        groups = {}
        for mode,records in windows["groups"].items():
            check()
            seq = [(r["x"],r["y"]) for r in records]
            observed = scores(parent,seq,build,serial=serial,preview=payload)
            check()
            groups[mode] = compare(records,observed)
            if captures is not None:
                captures.setdefault("serial" if serial else "batch", {})[mode] = observed
            first = []
            for i,trace in enumerate(observed):
                for j,(target,winner,nll) in enumerate(trace):
                    if target!=winner:
                        first.append((i,j,target,winner,nll))
                        break
            if not first:
                continue
            table = pieces(parent,build,{t for _,_,t,_,_ in first})
            queries = []
            for i,j,_,winner,_ in first:
                x,y = seq[i]
                queries.extend([(x,y),(x,y[:j]+[winner]+y[j+1:])])
            check()
            base = scores(parent,queries,build,serial=serial)
            check()
            edit = scores(parent,queries,build,serial=serial,preview=payload)
            check()
            for k,(i,j,t,w,nll) in enumerate(first):
                a,b = base[2*k][j],base[2*k+1][j]
                c,d = edit[2*k][j],edit[2*k+1][j]
                if (a[:2]!=(t,t) or b[:2]!=(w,t) or c!=(t,w,nll) or d[:2]!=(w,w)
                        or b[2]<a[2] or c[2]<d[2]):
                    raise ValueError("unreproducible window contrast")
                stop,piece = table[t]
                kind = ("termination" if stop or piece.startswith(b"\n")
                        else "interior" if j else "opening")
                x,y = seq[i]
                conflicts.append(Conflict(mode,i,j,kind,tuple(x+y[:j]),t,w,c[2]-d[2],b[2]-a[2]))
        report["serial" if serial else "batch"] = groups
    check()
    return conflicts,report


def retained(windows, captures, limit):
    """Rank one uncertain token per response preserved under both schedules."""
    validate(windows)
    if type(limit) is not int or not 1<=limit<=32:
        raise ValueError("invalid guard budget")
    choices = []
    for mode,records in windows["groups"].items():
        schedules = [captures[key][mode] for key in ("serial","batch")]
        for traces in schedules:
            compare(records,traces)
        for i,pair in enumerate(zip(*schedules,strict=True)):
            if all(t==w for trace in pair for t,w,_ in trace):
                choices.append(min((-loss,mode,i,j) for trace in pair
                                   for j,(_,_,loss) in enumerate(trace)))
    return [(mode,i,j) for _,mode,i,j in sorted(choices)[:limit]]


def correct(plan, delta, jacobian, lifts, *, protected=None):
    """Request the original native lead, bounding motion in sensitivity-weighted units."""
    import numpy as np

    matrix = np.asarray(jacobian,dtype=float)
    rhs = np.asarray(lifts,dtype=float)
    current = np.asarray(delta,dtype=float)
    if (current.ndim!=1 or current.shape!=plan.scale.shape or not np.isfinite(current).all()
            or not 1<=len(rhs)<=32 or not np.all(rhs>0)):
        raise ValueError("invalid correction")
    info = {}
    if protected is None:
        direction = plan.step(matrix,rhs)
    else:
        guards = np.asarray(protected,dtype=float)
        if (guards.ndim!=2 or guards.shape[1]!=current.size or not len(guards)
                or len(guards)+len(rhs)>32 or matrix.shape!=(len(rhs),current.size)):
            raise ValueError("invalid protection system")
        rows = guards*plan.scale
        norms = np.linalg.norm(rows,axis=1)
        if not np.isfinite(norms).all() or np.any(norms<=0):
            raise ValueError("unmeasurable protection")
        rows /= norms[:,None]
        _,singular,v = np.linalg.svd(rows,full_matrices=False)
        basis = v[singular>1e-10*singular[0]]

        def free(x):
            return x-(x@basis.T)@basis

        scaled = matrix*plan.scale
        projected = free(scaled)
        if np.any(np.linalg.norm(projected,axis=1)<=1e-10*np.linalg.norm(scaled,axis=1)):
            raise ValueError("repair blocked by protection")
        direction = free(plan.step(projected/plan.scale,rhs)/plan.scale)*plan.scale
    radius = np.linalg.norm(current/plan.scale)
    length = np.linalg.norm(direction/plan.scale)
    if not math.isfinite(radius+length) or min(radius,length)<=0:
        raise ValueError("no measurable correction")
    # Keep the full edit inside the frozen proposal radius.
    trial = current + direction*min(1.0,0.24999*radius/length)
    if protected is None:
        trial *= min(1.0,0.999999*radius/np.linalg.norm(trial/plan.scale))
    else:
        # Clip only the free component. Scaling the locked component violates guards.
        center = current/plan.scale
        start = free(center)
        end = start+free((trial-current)/plan.scale)
        if np.linalg.norm(start)<=1e-10*radius:
            raise ValueError("no free radius")
        if np.linalg.norm(end)>0:
            end *= min(1.,0.999999*np.linalg.norm(start)/np.linalg.norm(end))
        trial = current+(end-start)*plan.scale
    trial = trial.astype("f").astype(float)
    movement = np.linalg.norm((trial-current)/plan.scale)/radius
    size = np.linalg.norm(trial/plan.scale)/radius
    predicted = matrix@(trial-current)
    if (not np.isfinite(predicted).all() or not 0<movement<=0.25 or not 0<size<=1
            or not np.all(predicted>0)):
        raise ValueError("correction cannot improve every selected gap within bounds")
    if protected is not None:
        drift = np.max(np.abs(rows@((trial-current)/plan.scale)))/radius
        if not drift<=1e-6:
            raise ValueError("guard drift after rounding")
        info.update(guard_drift=float(drift),rank=len(basis))
    return trial,dict(**info,movement=float(movement),radius_ratio=float(size),predicted=predicted.tolist())
