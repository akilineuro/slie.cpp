"""Risk-weighted projection on debugger-selected coordinates."""

import numpy as np


class UpdatePlan:
    def __init__(self, profile, masks):
        risks = []
        for name, indices in masks.items():
            rows, cols = profile.shapes[name]
            indices = np.asarray(indices)
            if (
                indices.ndim != 1
                or indices.dtype.kind not in "iu"
                or not indices.size
                or indices.min() < 0
                or indices.max() >= rows * cols
                or np.unique(indices).size != len(indices)
            ):
                raise ValueError("invalid coordinate mask")
            r, c = np.divmod(indices, cols)
            risks.append(profile.importance(name, r, c))
        self.risk = np.concatenate(risks)
        if (
            not np.isfinite(self.risk).all()
            or np.any(self.risk < 0)
            or not np.any(self.risk)
        ):
            raise ValueError("missing sensitivity evidence")
        self.reference = float(np.median(self.risk[self.risk > 0]))
        # Diagonal regularization bounds the cost of using low-confidence estimates.
        self.scale = 1 / np.sqrt(1 + np.minimum(self.risk / self.reference, 99.0))

    def step(self, jacobian, residual):
        matrix = np.asarray(jacobian, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.scale):
            raise ValueError("incompatible gradient width")
        rhs = np.asarray(residual, dtype=float)
        if (
            not matrix.shape[0]
            or rhs.shape != (matrix.shape[0],)
            or not np.isfinite(matrix).all()
            or not np.isfinite(rhs).all()
        ):
            raise ValueError("invalid linear system")
        result = np.linalg.lstsq(matrix * self.scale, rhs, rcond=1e-5)[0]
        step = self.scale * result
        if step.ndim != 1 or not np.isfinite(step).all():
            raise ArithmeticError("invalid weighted projection")
        return step

    def minimum_change(self, jacobian, residual, delta, radius, equalities=0):
        """Minimize total weighted edit from the parent at the current linearization."""
        from slie_cpp.halfspaces import project_rows

        matrix = np.asarray(jacobian, dtype=float)
        rhs = np.asarray(residual, dtype=float)
        current = np.asarray(delta, dtype=float)
        if (
            matrix.ndim != 2
            or matrix.shape[1] != len(self.scale)
            or current.shape != self.scale.shape
            or rhs.shape != (len(matrix),)
            or not np.isfinite(radius)
            or radius <= 0
        ):
            raise ValueError("invalid minimum-change request")
        weighted, info = project_rows(
            np.zeros_like(current),
            matrix * self.scale,
            rhs + matrix @ current,
            equalities,
        )
        norm = float(np.linalg.norm(weighted))
        if not np.isfinite(norm) or norm > radius:
            raise ArithmeticError("minimum weighted edit exceeds radius")
        info.update(weighted_norm=norm, radius=radius, equalities=equalities)
        return self.scale * weighted - current, info

    def describe(self, delta):
        return {
            "median": self.reference,
            "count": len(self.scale),
            "minimum_scale": float(self.scale.min()),
            "maximum_scale": float(self.scale.max()),
            "estimated_risk": float(np.dot(self.risk, delta**2)),
            "norm": float(np.linalg.norm(delta)),
        }


def backtrack(delta, direction, loss, measure):
    """Accept only measured improvement, with at most eight forward probes."""
    for k in range(8):
        trial = delta + direction * (0.5**k)
        cost = measure(trial)
        if np.isfinite(cost) and cost < loss:
            return trial, 0.5**k
    return delta, 0.0


def unchanged_positions(reference, parent, masks):
    """Exclude selected coordinates whose decoded FP32 value differs from the anchor."""
    if (
        not masks
        or reference.keys() != parent.keys()
        or not masks.keys() <= parent.keys()
    ):
        raise ValueError("incompatible candidate matrices")
    retained = {}
    counts = {}
    for key, positions in masks.items():
        before, current = np.asarray(reference[key]), np.asarray(parent[key])
        indices = np.asarray(positions)
        if (
            before.shape != current.shape
            or before.ndim != 2
            or before.dtype != np.float32
            or current.dtype != np.float32
            or indices.ndim != 1
            or not len(indices)
            or indices.dtype.kind not in "iu"
            or indices.min() < 0
            or indices.max() >= current.size
            or len(np.unique(indices)) != len(indices)
        ):
            raise ValueError("invalid candidate coordinates")
        a, b = before.ravel()[indices], current.ravel()[indices]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("invalid checkpoint values")
        retained[key] = indices[a == b]
        if not len(retained[key]):
            raise ValueError("all proposed positions previously changed")
        counts[key] = {
            "proposed": len(indices),
            "excluded": len(indices) - len(retained[key]),
        }
    return retained, counts


def protection_check(rows, baseline, goals, measured, winners):
    """Apply independent parent-relative limits to each tagged guard group."""
    from slie_cpp.guard_audit import guard_passed

    groups = {}
    for i, row in enumerate(rows):
        if "guard" in row:
            groups.setdefault(row["guard"], []).append(i)
    result = {}
    untagged = [i for i, row in enumerate(rows)
                if "guard" not in row and not row.get("repair") and "winner" in row]
    if untagged:
        lost = sum(int(winners[i] != rows[i]["winner"]) for i in untagged)
        result["winner"] = dict(lost=lost, passed=not lost)
    for name, indices in groups.items():
        a, b, floor = (
            np.asarray(v, dtype=float)[indices] for v in (baseline, measured, goals)
        )
        if not all(np.isfinite(values).all() for values in (a, b, floor)):
            raise ArithmeticError("invalid protection measurement")
        # Guard margins are target log odds, so NLL = softplus(-margin).
        increase = float(np.mean(np.logaddexp(0.0, -b) - np.logaddexp(0.0, -a)))
        drift = float(np.maximum(0, floor - b).sum() - np.maximum(0, floor - a).sum())
        failures = sum(int(winners[i] != rows[i]["target"]) for i in indices)
        result[name] = dict(
            lost=failures,
            mean_nll_increase=increase,
            extra_shortfall=drift,
            passed=bool(guard_passed(failures, increase) and drift <= 0.0),
        )
    return result


def recovery_radius(first_length, baseline, expected, measured):
    """Discount the first edit length by relative repair forecast error."""
    parent, forecast, actual = (np.asarray(x, dtype=float)
                                for x in (baseline, expected, measured))
    if (parent.ndim != 1 or not parent.size or forecast.shape != parent.shape
            or actual.shape != parent.shape or not np.isfinite(first_length)
            or first_length <= 0 or not all(np.isfinite(x).all()
                                             for x in (parent, forecast, actual))):
        raise ValueError("invalid recovery evidence")
    predicted = np.linalg.norm(forecast - parent)
    error = np.linalg.norm(forecast - actual)
    if not np.isfinite(predicted + error):
        raise ArithmeticError("invalid repair forecast")
    if not predicted:
        return float(first_length)
    return float(first_length * (predicted / (predicted + error)))


def limit_recovery(direction, radius, plan=None):
    """Constrain an ordinary displacement in the planner's sensitivity metric."""
    move = np.asarray(direction, dtype=float)
    scale = np.ones_like(move) if plan is None else np.asarray(plan.scale, dtype=float)
    if (move.ndim != 1 or not move.size or move.shape != scale.shape
            or not np.isfinite(radius) or radius <= 0 or np.any(scale <= 0)
            or not np.isfinite(scale).all()):
        raise ValueError("invalid recovery step")
    length = np.linalg.norm(move / scale)
    if not np.isfinite(length):
        raise ArithmeticError("invalid recovery length")
    fraction = float(radius / length) if length > radius else 1.0
    return move * fraction, dict(radius=radius, requested=float(length), fraction=fraction)


def restore_step(delta, jacobian, baseline, measured, protected, plan=None):
    """Restore parent margins at the first trial, inside its weighted edit radius.

    Zero targets on repair, answer-pair and rival derivatives request no change.
    Projection onto the parent-centered ball bounds the edit even for a nearly
    singular derivative. Only the next real forward pass can establish safety.
    """
    current = np.asarray(delta, dtype=float)
    matrix = np.asarray(jacobian, dtype=float)
    parent = np.asarray(baseline, dtype=float)
    values = np.asarray(measured, dtype=float)
    mask = np.asarray(protected)
    if (current.ndim != 1 or matrix.ndim != 2 or matrix.shape[1] != current.size
            or parent.ndim != 1 or matrix.shape[0] < parent.size
            or parent.shape != values.shape or mask.shape != values.shape
            or mask.dtype.kind != "b"
            or not all(np.isfinite(x).all() for x in (current, matrix, parent, values))):
        raise ValueError("invalid restoration system")
    scale = plan.scale if plan is not None else np.ones_like(current)
    rhs = np.zeros(len(matrix))
    rhs[:len(parent)] = np.where(mask, np.maximum(0, parent - values), 0)
    center = current / scale
    radius = np.linalg.norm(center)
    if not np.isfinite(radius):
        raise ArithmeticError("invalid restoration radius")
    if not radius or not rhs.any():
        return None
    move = np.linalg.lstsq(matrix * scale, rhs, rcond=1e-5)[0]
    length = np.linalg.norm(move)
    if not np.isfinite(length):
        raise ArithmeticError("invalid confidence correction")
    if not length:
        return None
    # Leave room for FP32 rounding when the fitter materializes the delta.
    limit = 1.0 - 4 * np.finfo(np.float32).eps
    trial = center + move * min(1.0, 0.25 * limit * radius / length)
    norm = np.linalg.norm(trial)
    if norm > radius * limit:
        trial *= radius * limit / norm
    candidate = (trial * scale).astype(np.float32).astype(float)
    if (not np.isfinite(candidate).all() or np.linalg.norm(candidate / scale) > radius
            or np.linalg.norm((candidate - current) / scale) > 0.25 * radius):
        return None
    change = candidate - current
    # Reject a clipped proposal that cannot even reduce the predicted deficit.
    projected = values + matrix[:len(parent)] @ change
    if (not np.isfinite(projected).all()
            or np.maximum(0, parent[mask] - projected[mask]).sum() >= rhs.sum()):
        return None
    return candidate


def restore_joint(delta, jacobian, baseline, measured, repair, plan=None):
    """Propose a bounded correction with positive repair and parent guard floors.

    The trailing rows hold auxiliary comparisons fixed to first order. A
    successful forecast must still pass a separate nonlinear measurement.
    """
    from .halfspaces import project_rows

    from .streamed_joint import StreamedJacobian

    streamed = isinstance(jacobian, StreamedJacobian)
    matrix = jacobian if streamed else np.asarray(jacobian, dtype=float)
    current, parent, values = (
        np.asarray(x, dtype=float) for x in (delta, baseline, measured)
    )
    mask = np.asarray(repair)
    scale = np.ones_like(current) if plan is None else np.asarray(plan.scale, dtype=float)
    if (current.ndim != 1 or not current.size or scale.shape != current.shape
            or np.any(scale <= 0) or len(matrix.shape) != 2 or matrix.shape[1] != current.size
            or values.ndim != 1 or matrix.shape[0] < len(values) or parent.shape != values.shape
            or mask.dtype.kind != "b" or mask.shape != values.shape
            or not mask.any() or mask.all()
            or (not streamed and not np.isfinite(matrix).all())
            or not all(np.isfinite(x).all() for x in (current, parent, values, scale))):
        raise ValueError("invalid joint restoration system")
    lost = (~mask) & (values < parent)
    center = current / scale
    radius = np.linalg.norm(center)
    if not np.isfinite(radius):
        raise ArithmeticError("invalid joint restoration radius")
    if not radius or not lost.any() or np.any(values[mask] <= 0):
        return None

    # Leave half of each repair lead available for compensation. Ask for a
    # small buffer only on deficient guards, so flat satisfied rows stay valid.
    floors = np.where(mask, values * 0.5, parent)
    floors[lost] += np.sqrt(np.finfo(np.float32).eps)
    rhs = np.zeros(matrix.shape[0])
    rhs[:len(values)] = floors - values
    equalities = len(rhs) - len(values)
    if streamed:
        offset = matrix.prepare(scale, center)
    else:
        scaled = matrix * scale

    def project(bounds):
        if streamed:
            return matrix.project(scale, bounds, equalities)
        return project_rows(np.zeros_like(center), scaled, bounds, equalities)[0]

    try:
        move = project(rhs)
    except ArithmeticError:
        return None
    trial = center + move
    norm = np.linalg.norm(trial)
    if not np.isfinite(norm):
        return None
    bound = radius * (1 - 4 * np.finfo(np.float32).eps)
    if norm > bound:
        # Contract toward the smallest feasible edit. Moving toward zero
        # instead would change fixed comparisons and dilute guard buffers.
        try:
            anchor = project(rhs + (offset if streamed else scaled @ center))
        except ArithmeticError:
            return None
        room = bound * bound - anchor @ anchor
        if not np.isfinite(room) or room < 0:
            return None
        # The segment is feasible by convexity. Intersect it with the ball.
        ray = trial - anchor
        length = np.linalg.norm(ray)
        if not np.isfinite(length) or not length:
            return None
        unit = ray / length
        offset = anchor @ unit
        trial = anchor + unit * (np.hypot(offset, np.sqrt(room)) - offset)
    candidate = (trial * scale).astype(np.float32).astype(float)
    change = candidate - current
    # Check the actual FP32 edit, including cases that needed no contraction.
    # Allow coordinate rounding and the projection solver's numerical tolerance.
    if streamed:
        forecast = matrix.verify(scale, trial, change, len(values), radius)
        if forecast is None:
            return None
        predicted = values + forecast
    else:
        fixed = scaled[len(values):]
        residual = np.abs(fixed @ (change / scale))
        tolerance = (np.finfo(np.float32).eps * (np.abs(fixed) @ np.abs(trial))
                     + 2e-10 * np.linalg.norm(fixed, axis=1) * radius)
        if not np.isfinite(residual).all() or np.any(residual > tolerance):
            return None
        predicted = values + matrix[:len(values)] @ change
    fraction = np.linalg.norm(change / scale) / radius
    ratio = np.linalg.norm(candidate / scale) / radius
    if (not np.isfinite(predicted).all() or not 0 < fraction <= 0.25 or not ratio <= 1
            or np.any(predicted[mask] <= 0) or np.any(predicted[~mask] < parent[~mask])):
        return None
    return candidate, dict(change_fraction=float(fraction), norm_ratio=float(ratio),
                           predicted_min_repair=float(predicted[mask].min()),
                           predicted_min_clearance=float((predicted-parent)[~mask].min()))
