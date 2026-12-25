"""Find a joint winning interval along a bounded ordinary training direction."""

import numpy as np


def winning_interval(logits, slope, target):
    """Intersect all strict target-vs-rival inequalities on the unit segment."""
    z, d = (np.asarray(v, dtype=float) for v in (logits, slope))
    if (z.ndim != 1 or z.size < 2 or d.shape != z.shape
            or type(target) is not int or not 0 <= target < z.size
            or not np.isfinite(z).all() or not np.isfinite(d).all()):
        raise ValueError("invalid directional logits")
    gap, change = z[target] - z, d[target] - d
    gap[target] = np.inf
    end = gap + change
    behind, overtaken = gap <= 0, end <= 0
    if np.any(behind & overtaken):
        return None
    lo = np.max(-gap[behind] / change[behind], initial=0.)
    hi = np.min(-gap[overtaken] / change[overtaken], initial=1.)
    if not lo < hi:
        return None
    return float(lo), float(hi), bool(overtaken.any()), not behind.any()


def balance(net, current, indices, direction, rows, margins, *, feedback=None):
    """Use local CPU derivatives only. The next measured step retains all vetoes."""
    import mlx.core as mx

    lo, hi, threatened = 0., 1., 0
    with mx.stream(mx.cpu):
        tangent = []
        offset = 0
        for key, index in indices.items():
            w = current[key]
            segment = mx.array(direction[offset:offset+index.size], dtype=w.dtype)
            tangent.append(mx.zeros_like(w).flatten().at[index].add(segment).reshape(w.shape))
            offset += index.size
        if offset != len(direction) or list(indices) != list(current):
            raise ValueError("inconsistent edit coordinates")
        for i, (row, measured) in enumerate(zip(rows, margins, strict=True)):
            if not row["repair"]:
                continue

            def forward(*params, row=row):
                weights = dict(zip(current, params, strict=True))
                return net.logits(weights, row["x"])

            (z,), (d,) = mx.jvp(forward, list(current.values()), tangent)
            mx.eval(z,d)
            interval = winning_interval(z, d, row["target"])
            if interval is None:
                return direction, dict(applied=False, reason="no_interval")
            if feedback is not None:
                feedback.capture(i, row["target"], z, d)
            left, right, loses, leading = interval
            if (measured > 0) != leading:
                return direction, dict(applied=False, reason="device_disagreement")
            lo, hi = max(lo,left), min(hi,right)
            threatened += int(loses)
            if lo >= hi:
                return direction, dict(applied=False, reason="disjoint")
    if not threatened:
        return direction, dict(applied=False, reason="full_step")
    fraction = (lo + hi) / 2
    return direction * fraction, dict(applied=True, fraction=fraction,
                                      lower=lo, upper=hi, threatened=threatened)


class ForecastFeedback:
    """One-step scratch for full-vocabulary quadratic gap estimates."""

    def __init__(self, direction, budget=32 << 20):
        self.direction = direction
        self.remaining = budget
        self.records = {}
        self.fractions = np.arange(1, 64, dtype=float) / 64
        self.minimum = np.full_like(self.fractions, np.inf)
        self.observed = 0

    def capture(self, index, target, logits, slope):
        if self.remaining < 0:
            return
        z, d = np.asarray(logits), np.asarray(slope)
        self.remaining -= z.nbytes + d.nbytes
        if self.remaining < 0:
            self.records.clear()
            return
        self.records[index] = (target, z.copy(), d.copy())

    def observe(self, index, actual, fraction):
        """Fit each rival gap to the start, initial slope and measured endpoint."""
        target, start, slope = self.records.pop(index)
        end = np.asarray(actual,dtype=float)
        if (not 0 < fraction < 1 or end.shape != start.shape or not np.isfinite(end).all()):
            raise ValueError("invalid feedback observation")
        z = start.astype(float)
        d = slope.astype(float)
        a = z[target] - z
        b = d[target] - d
        c = (end[target] - end - a - fraction*b) / (fraction*fraction)
        # The linear minimum plus the worst quadratic contribution is a
        # lower bound throughout [0,1]. Skip rivals that cannot set the minimum.
        active = np.ones(len(a),dtype=bool)
        active[target] = False
        ceiling = np.min((a + np.maximum(b,0) + np.maximum(c,0))[active])
        active &= a + np.minimum(b,0) + np.minimum(c,0) <= ceiling
        a, b, c = a[active], b[active], c[active]
        for i,t in enumerate(self.fractions):
            self.minimum[i] = min(self.minimum[i], float(np.min(a+t*(b+t*c))))
        self.observed += 1

    def correction(self, fraction, count):
        if self.records or self.observed != count or not np.isfinite(self.minimum).all():
            raise ValueError("incomplete recovery observation")
        best = int(np.argmax(self.minimum))
        selected = float(self.fractions[best])
        if self.minimum[best] <= 0 or abs(selected-fraction) <= np.finfo(np.float32).eps:
            return None, dict(applied=False)
        return ((selected-fraction)*self.direction,
                dict(applied=True, fraction=selected, predicted_min=float(self.minimum[best])))
