"""Offline replay protection for optimizer proposals. No release authority."""
import numpy as np

from .replay_roles import roles
from .replay_step import project_step


def classify(lengths, margins):
    if not lengths or any(type(n) is not int or n < 1 for n in lengths):
        raise ValueError("invalid response lengths")
    gaps = np.asarray(margins, dtype=float)
    if gaps.shape != (sum(lengths),) or not np.isfinite(gaps).all():
        raise ValueError("invalid decision margins")
    result = []
    for n in lengths:
        result.extend(roles(bool(x > 0) for x in gaps[len(result):len(result)+n]))
    return tuple(result)


def guarded_step(current, proposal, lengths, measure, gradient, *, required=(),
                 storage=np.float32, max_bytes=128 << 20):
    """Recheck every response after casting, including newly won prefixes.

    measure returns target minus strongest rival margins and rival IDs.
    gradient returns d(target - specified rival)/d(params) at current.
    Each invocation derives fresh guards from the entire supplied bank.
    """
    start, end = (np.asarray(v, dtype=float) for v in (current, proposal))
    if (start.ndim != 1 or not start.size or end.shape != start.shape
            or not np.isfinite(start).all() or not np.isfinite(end).all()
            or storage not in (np.float16, np.float32, np.float64)
            or not np.array_equal(start, start.astype(storage))
            or type(max_bytes) is not int or max_bytes < 1):
        raise ValueError("invalid optimizer proposal")

    def inspect(values):
        margins, rivals = measure(values)
        labels = classify(lengths, margins)
        rivals = tuple(rivals)
        if len(rivals) != len(labels) or any(type(i) is not int or i < 0 for i in rivals):
            raise ValueError("invalid rival identities")
        return np.asarray(margins, dtype=float), rivals, labels

    before, _, labels = inspect(start.astype(storage))
    keep = [i for i, name in enumerate(labels) if name == "earned"]
    if any(type(i) is not int or i not in keep for i in required):
        raise PermissionError("missing prior earned decision")
    raw = end.astype(storage)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite stored weights")
    after, rivals, trial = inspect(raw)
    threatened = [i for i in keep if trial[i] != "earned" and after[i] <= 0]
    result = raw
    audit = dict(roles=labels, before=before.tolist(), proposed=after.tolist(),
                 threatened=threatened)
    if threatened:
        capacity = max_bytes // start.nbytes
        if not capacity:
            raise MemoryError("one replay gradient exceeds budget")
        # Later projections can reintroduce earlier conflicts. The full
        # remeasurement below remains mandatory even for a single group.
        delta = end-start
        diagnostics = []
        for offset in range(0, len(threatened), capacity):
            group = threatened[offset:offset+capacity]
            guards = [gradient(i, rivals[i]) for i in group]
            delta, metrics = project_step(delta, guards)
            diagnostics.append(metrics)
            del guards
        stored = (start+delta).astype(storage)
        if not np.isfinite(stored).all():
            raise ValueError("nonfinite projection")
        audit.update(projection=diagnostics,
                     rounding=float(np.linalg.norm(stored.astype(float)-start-delta)))
        result = stored
        after, _, trial = inspect(result)
    lost = [i for i in keep if trial[i] != "earned"]
    audit.update(checked=after.tolist(), lost=lost, accepted=not lost)
    return (start.astype(storage) if lost else result), audit


def confidence_votes(lengths, labels, targets, before, after, winners):
    """Keep the planner's confidence limits separate for each earned prefix."""
    from .internal_debug import guard_goals
    from .planner import protection_check

    total = sum(lengths)
    if (not lengths or any(type(n) is not int or n <= 0 for n in lengths)
            or any(len(v) != total for v in (labels, targets, before, after, winners))):
        raise ValueError("misaligned confidence evidence")
    result = []
    start = 0
    for index, n in enumerate(lengths):
        part = tuple(labels[start:start+n])
        if part != roles(label != "repair" for label in part):
            raise ValueError("inconsistent replay labels")
        count = part.count("earned")
        if count:
            ids = slice(start, start+count)
            rows = [dict(target=t, guard="confidence", repair=False) for t in targets[ids]]
            base = np.asarray(before[ids], dtype=float)
            trial = np.asarray(after[ids], dtype=float)
            if base.shape != (count,) or trial.shape != (count,):
                raise ValueError("invalid confidence measurements")
            goals = guard_goals(rows, base)
            vote = protection_check(rows, base, goals, trial, winners[ids])["confidence"]
            result.append(dict(response=index, count=count, **vote))
        start += n
    return result


def _restore(start, trial, lengths, targets, report, measurements, measure, derivative, budget):
    """One bounded correction. Recheck all prior and newly reached positions."""
    from .planner import restore_joint

    before = report["roles"]
    reached = classify(lengths, report["checked"])
    indices = [i for i,label in enumerate(reached) if label == "earned"]
    gained = np.array([before[i] != "earned" for i in indices], dtype=bool)
    details = report["restoration"] = {"accepted": False}
    if not gained.any():
        details["reason"] = "no_gain"
        return None
    if 2*trial.size*8 > budget:
        details["reason"] = "gradient_budget"
        return None
    initial = measurements[0][0]
    checked = measurements[-1][0]
    base = [initial[i] for i in indices]
    margins = [report["checked"][i] if new else checked[i]
               for i,new in zip(indices,gained,strict=True)]
    from .streamed_joint import StreamedJacobian

    if len(indices)*trial.size*8 > budget:
        matrix = StreamedJacobian(len(indices), trial.size,
                                  lambda j: derivative(indices[j], gained[j]), budget)
    else:
        matrix = np.empty((len(indices), trial.size), dtype=float)
        for row,i,new in zip(matrix,indices,gained,strict=True):
            row[:] = derivative(i,new)
    delta = trial.astype(float)-start
    solution = restore_joint(delta, matrix, base, margins, gained)
    if isinstance(matrix, StreamedJacobian):
        details["streamed"] = matrix.stats()
    if solution is None:
        details["reason"] = "infeasible"
        return None
    change, forecast = solution
    details["forecast"] = forecast
    stored = (start.astype(float)+change).astype(np.float32)
    actual = stored.astype(float)-start
    radius = np.linalg.norm(delta)
    if (not np.isfinite(stored).all() or np.linalg.norm(actual) > radius
            or np.linalg.norm(actual-delta) > .25*radius):
        details["reason"] = "storage_radius"
        return None
    gaps,_ = measure(stored)
    final = classify(lengths,gaps)
    lost = [i for i in indices if final[i] != "earned"]
    votes = confidence_votes(lengths,before,targets,initial,*measurements[-1])
    details.update(checked=gaps, lost=lost, confidence=votes)
    if lost or not all(v["passed"] for v in votes):
        details["reason"] = "remeasurement"
        return None
    details["accepted"] = True
    return stored


def mlx_protection(net, assemble, sequences, native_roles, audit, *, max_bytes=128 << 20, check_move=None):
    """Build a growth_trial.update hook over fixed authorized offline sequences."""
    import mlx.core as mx
    from .internal_debug import log_odds

    decisions, required, lengths = [], [], []
    for (x,y), row in zip(sequences, native_roles, strict=True):
        if (not x or not y or len(row) != len(y) or any(type(i) is not int or i < 0
                for i in (*x,*y)) or tuple(row) != roles(v != "repair" for v in row)):
            raise ValueError("invalid replay binding")
        lengths.append(len(y))
        for j, target in enumerate(y):
            if row[j] == "earned":
                required.append(len(decisions))
            decisions.append((list(x)+list(y[:j]),target))
    if not decisions or len(decisions) > 256 or sum(len(x) for x,_ in decisions) > 65536:
        raise ValueError("invalid replay size")

    def protect(params, proposed, replay):
        keys = sorted(params)
        if (not keys or set(proposed) != set(keys)
                or any(params[k].dtype != mx.float32 or proposed[k].dtype != mx.float32
                       or params[k].shape != proposed[k].shape for k in keys)):
            raise ValueError("incompatible parameter layout")
        offsets = np.cumsum([params[k].size for k in keys])

        def flat(values):
            return np.concatenate([np.asarray(values[k]).reshape(-1) for k in keys])

        def unpack(values):
            return {k: mx.array(v.reshape(params[k].shape)) for k,v in
                    zip(keys, np.split(values, offsets[:-1]), strict=True)}

        # guarded_step measures the start first and the final stored proposal
        # last, even when it has to project a threatened winner.
        measurements = []

        def measure(values):
            if check_move is not None:
                check_move(values)
            weights = assemble(unpack(values))
            margins, rivals = [], []
            odds, winners = [], []
            for x,target in decisions:
                raw = net.logits(weights,x)
                logits = np.array(raw, dtype=float, copy=True)
                if (logits.ndim != 1 or len(logits)<2 or target >= len(logits)
                        or not np.isfinite(logits).all()):
                    raise ValueError("invalid replay logits")
                odds.append(float(log_odds(raw, target).item()))
                winners.append(int(logits.argmax()))
                score = logits[target]
                logits[target] = -np.inf
                rival = int(logits.argmax())
                margins.append(score-logits[rival])
                rivals.append(rival)
            measurements.append((odds,winners))
            return margins,rivals

        def gradient(i, rival):
            x,target = decisions[i]
            def gap(values):
                logits = net.logits(assemble(values),x)
                return logits[target]-logits[rival]
            return flat(mx.grad(gap)(params))

        output, report = guarded_step(flat(params), flat(proposed), lengths,
                                      measure, gradient, required=required, max_bytes=max_bytes)
        votes = confidence_votes(lengths, report["roles"], [t for _,t in decisions],
                                 measurements[0][0], *measurements[-1])
        report["confidence"] = votes
        report["accepted"] = report["accepted"] and all(v["passed"] for v in votes)
        if not report["accepted"] and not report["lost"]:
            # Differentiate at the rejected proposal, never the parent.
            values = unpack(output)

            def derivative(i, new):
                x,target = decisions[i]

                def objective(weights):
                    logits = net.logits(assemble(weights),x)
                    if not new:
                        return log_odds(logits,target)
                    others = mx.where(mx.arange(logits.size)==target,-mx.inf,logits)
                    return logits[target]-mx.max(others)

                return flat(mx.grad(objective)(values))

            restored = _restore(flat(params), output, lengths, [t for _,t in decisions],
                                report, measurements, measure, derivative, max_bytes)
            if restored is not None:
                output = restored
                report["accepted"] = True
        audit.append(report)
        return unpack(output) if report["accepted"] else params
    return protect
