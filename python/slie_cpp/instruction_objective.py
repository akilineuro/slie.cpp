"""Offline pair constraints for host-authorized, independently verified training examples."""
import numpy as np

from .sequence_proposal import propose


def bind(sequences, pairs, verify):
    """Verify both correct and crossed assignments. Unknowns cannot be negatives."""
    frozen = tuple((tuple(x), tuple(y)) for x,y in sequences)
    pairs = tuple(pairs)
    if not pairs or not callable(verify) or len(frozen) > 256:
        raise ValueError("missing or oversized training bank")
    seen = set()
    work = tokens = 0
    for pair in pairs:
        if (type(pair) is not tuple or len(pair) != 2 or pair[0] == pair[1]
                or any(type(i) is not int or not 0 <= i < len(frozen) or i in seen for i in pair)):
            raise ValueError("invalid or overlapping training pair")
        seen.update(pair)
        (x,a),(z,b) = (frozen[i] for i in pair)
        if (not x or not z or x == z or not a or not b
                or any(type(t) is not int or t < 0 for t in (*x,*z,*a,*b))
                or a[:len(b)] == b or b[:len(a)] == a):
            raise ValueError("need distinct prompts and divergent complete answers")
        for i in pair:
            for j in pair:
                n = len(frozen[j][1])
                work += n
                tokens += n*len(frozen[i][0])+n*(n-1)//2
    if work > 256 or tokens > 65536:
        raise ValueError("contrast scoring budget exceeded")
    for pair in pairs:
        for i in pair:
            for j in pair:
                if verify(i,frozen[j][1]) is not (i == j):
                    raise PermissionError("unverified or ambiguous contrast")
    return frozen,pairs


def metrics(gaps):
    """Both columns are log P(left answer) minus log P(right answer)."""
    values = np.asarray(gaps,dtype=float)
    if (values.ndim != 2 or not len(values) or values.shape[1] != 2
            or not np.isfinite(values).all()):
        raise ValueError("invalid paired margins")
    preference = values[:,0]/2 + values[:,1]/2
    sensitivity = values[:,0]/2 - values[:,1]/2
    return preference,sensitivity


def constraints(gaps, gradients, lead):
    """Both instructions must win. Bound the common preference and retain sensitivity."""
    pref,sens = metrics(gaps)
    g = np.asarray(gradients,dtype=float)
    if (g.ndim != 3 or g.shape[:2] != (len(pref),2) or not g.shape[2]
            or not np.isfinite(g).all() or not np.isfinite(lead) or lead <= 0):
        raise ValueError("invalid pair derivatives or lead")
    common = g[:,0]/2 + g[:,1]/2
    selective = g[:,0]/2 - g[:,1]/2
    # Each group is an independent floor on J @ displacement.
    matrix = np.vstack((g[:,0],-g[:,1],common,-common,selective))
    bounds = np.concatenate((lead-sens-pref,lead-sens+pref,-lead-pref,pref-lead,
                             np.maximum(lead-sens,0)))
    return matrix,bounds


def measure(net, weights, frozen, pairs, *, key=None, ids=None):
    """Measure the first divergence and full log likelihood ratio for both prompts."""
    rows, jacobian = [], []
    use_grad = key is not None
    if use_grad:
        from .gradient_geometry import gather, margin_factors, _factors
        if weights or ids is None:
            raise ValueError("derivatives require the unmodified parent")

    def score(x, target, rival=None):
        import mlx.core as mx
        z = net.logits(weights,list(x))
        if (z.ndim != 1 or len(z)<2 or max(target, rival or 0)>=len(z)
                or not mx.all(mx.isfinite(z)).item()):
            raise ValueError("invalid logits for pair")
        value = z[target] - (z[rival] if rival is not None else mx.logsumexp(z))
        if not use_grad:
            return float(value.item()),None
        row = dict(x=list(x),target=target,repair=rival is not None)
        if rival is None:
            def log_probability(logits):
                return logits[target] - mx.logsumexp(logits)
            with mx.stream(mx.cpu):
                parts = _factors(net,list(x),target,None,True,log_probability,keys={key})
        else:
            parts = margin_factors(net,row,keys={key},rival=rival)
        return float(value.item()), gather(parts,{key:ids})

    for i,j in pairs:
        (x,a),(z,b) = frozen[i],frozen[j]
        pos = next(k for k,(u,v) in enumerate(zip(a,b)) if u!=v)
        first, full, first_g, full_g = [],[],[],[]
        for prompt in (x,z):
            gap,change = score(prompt+a[:pos],a[pos],b[pos])
            first.append(gap)
            if use_grad:
                first_g.append(change.copy())
            for sign,y in ((1,a),(-1,b)):
                for k in range(pos+1,len(y)):
                    val,deriv = score(prompt+y[:k],y[k])
                    gap += sign*val
                    if use_grad:
                        change += sign*deriv
            full.append(gap)
            if use_grad:
                full_g.append(change)
        rows.extend((first,full))
        if use_grad:
            jacobian.extend((first_g,full_g))
    return np.asarray(rows), np.asarray(jacobian) if use_grad else None


def plan(matrix, bounds, gaps, gradients, lead=1.5, *, movement=None):
    """Add paired objectives to the existing repair and guard system."""
    extra,lower = constraints(gaps,gradients,lead)
    if (matrix.ndim != 2 or not len(matrix) or matrix.shape[1]!=extra.shape[1]
            or bounds.shape != (len(matrix),)):
        raise ValueError("misaligned repair constraints")
    # Leave rounding room on the two directional floors. The measured
    # acceptance threshold remains unchanged, including after projection.
    n = len(gaps)
    buffer = np.sqrt(np.finfo(np.float32).eps)*lead
    lower[:2*n] += buffer
    # The average of both directional floors already implies the buffered
    # sensitivity floor. Avoid a nearly parallel redundant constraint.
    keep = metrics(gaps)[1] > lead + buffer
    extra = np.vstack((extra[:4*n], extra[4*n:][keep]))
    lower = np.concatenate((lower[:4*n], lower[4*n:][keep]))
    rows = np.vstack((matrix,extra))
    floors = np.concatenate((bounds,lower))
    if movement is not None:
        movement.preflight(np.asarray(gaps),np.asarray(gradients),lead)
        rows *= movement.scale
    try:
        stored,info = propose(rows,floors)
    except ArithmeticError:
        # The numerical fallback sees the identical linear system. No
        # gradients are recomputed and the candidate still needs every veto.
        from .active_projection import minimum_step
        if len(rows)>1024:
            raise
        move,info = minimum_step(rows,floors)
        stored = move.astype(np.float32)
        if not np.isfinite(stored).all():
            raise ArithmeticError("nonfinite active projection")
        info["norm"] = float(np.linalg.norm(move))
    if movement is not None:
        movement.test("minimum_norm",info["norm"])
        stored = (stored*movement.scale).astype(np.float32)
        movement.check(stored)
        info.update(weighted_norm=info["norm"],norm=float(np.linalg.norm(stored)),
                    sensitivity_floor=movement.lower)
    return stored,info


def check(before, after, lead=1.5):
    """Veto a nonlinear or rounded result that no longer distinguishes both answers."""
    _,initial = metrics(before)
    pref,sens = metrics(after)
    if initial.shape!=sens.shape or not np.isfinite(lead) or lead<=0:
        raise ValueError("inconsistent pair comparison")
    clearance = sens-abs(pref)
    return dict(min_lead=float(clearance.min()),max_preference=float(abs(pref).max()),
                min_sensitivity_change=float((sens-initial).min()),
                passed=bool(np.all(clearance>=lead) and np.all(abs(pref)<=lead)
                            and np.all(sens>=initial)))


def paired_step(net, sequences, native_roles, offset, pairs, verify, *, limit=16384,
                budget=128 << 20, selection="target", profile=None, checkpoint=None, radius=None):
    """One CPU proposal on approved training examples. Return no delta on any veto."""
    import mlx.core as mx
    from .earned_step import mlx_protection
    from .instruction_selection import Movement, RadiusExceeded, coordinate_scale, weighted_selector
    from .sequence_proposal import decisions, select, linear_system

    if type(budget) is not int or budget < 1:
        raise ValueError("invalid derivative budget")
    frozen,pairs = bind(sequences,pairs,verify)
    repairs,guards = decisions(frozen,native_roles,offset)
    if not repairs or not guards:
        raise ValueError("need both repairs and earned decisions")
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid coordinate limit")
    # Include both divergence and full-answer derivative systems.
    if (len(repairs)+len(guards)+10*len(pairs))*limit*8 > budget:
        raise MemoryError("paired constraint matrix exceeds budget")
    report = dict(accepted=False,pairs=len(pairs),repairs=len(repairs),guards=len(guards))
    with mx.stream(mx.cpu):
        bounded = profile is not None or radius is not None or checkpoint is not None
        if (bounded and (profile is None or checkpoint is None or radius is None)
                or not bounded and selection!="target"):
            raise ValueError("weighted selection requires a bound profile and radius")
        selector = weighted_selector(profile,checkpoint,net,frozen,pairs,selection) if bounded else None
        key,ids,ranking = select(net,repairs,limit,coordinate_score=selector)
        movement = None
        if bounded:
            scale = coordinate_scale(profile,checkpoint,key,net.w[key].shape)[ids]
            movement = Movement(scale,radius,np.asarray(net.w[key]).reshape(-1)[ids])
            report.update(selection=selection,radius=radius,measurements=movement.history,
                          coordinates=len(ids))
        report.update(key=key, ranking=ranking)
        matrix,bounds = linear_system(net,key,ids,repairs+guards)
        gaps,grads = measure(net,{},frozen,pairs,key=key,ids=ids)
        report["before"] = gaps.tolist()
        try:
            delta,report["solve"] = plan(matrix,bounds,gaps,grads,movement=movement)
        except RadiusExceeded as error:
            report.update(reason="radius",phase=error.phase,required=error.norm)
            return None,report
        except ArithmeticError:
            report["reason"] = "no_feasible_step"
            return None,report
        loc = mx.array(ids.astype("i"))
        base = net.w[key]
        def assemble(v):
            return {key:base.flatten().at[loc].add(v[key]).reshape(base.shape)}

        audit = []
        hook = mlx_protection(net,assemble,frozen,native_roles,audit,max_bytes=budget,
                              check_move=movement.check if bounded else None)
        try:
            output = hook({key:mx.zeros((len(ids),))},{key:mx.array(delta)},[])
        except RadiusExceeded as error:
            report.update(reason="radius",phase=error.phase,required=error.norm)
            return None,report
        report["replay"] = audit[0]
        if not audit[0]["accepted"]:
            report["reason"] = "replay"
            return None,report
        weights = assemble(output)
        measured,_ = measure(net,weights,frozen,pairs)
        vote = check(gaps,measured)
        report.update(after=measured.tolist(),contrast=vote)
        if not vote["passed"]:
            report["reason"] = "contrast"
            return None,report
        # Winning against the specified alternative can still lose to a third token.
        failures = []
        for i in sorted({i for pair in pairs for i in pair}):
            x,y = frozen[i]
            for j,target in enumerate(y):
                z = net.logits(weights,list(x+y[:j]))
                if not mx.all(mx.isfinite(z)).item() or int(mx.argmax(z).item())!=target:
                    failures.append((i,j))
                    break
        if failures:
            report.update(reason="generation",failures=failures)
            return None,report
        report["accepted"] = True
        return (key,ids,np.asarray(output[key]).copy()),report
