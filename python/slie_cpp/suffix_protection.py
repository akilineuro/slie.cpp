"""Preserve verified dependent continuations without freezing their repair prefixes."""


def dependent_guards(rows):
    """Only a marked response can establish the dependency."""
    result = set()
    end = 0
    for i, row in enumerate(rows):
        if "response_length" in row:
            length = row["response_length"]
            if (
                i < end
                or type(length) is not int
                or length < 2
                or i + length > len(rows)
            ):
                raise ValueError("invalid shared response")
            end = i + length
            expected = row["x"]
            failed = False
        if i >= end:
            continue
        if row["x"] != expected:
            raise ValueError("broken shared response")
        if row["repair"]:
            failed = True
        elif failed and row.get("guard") == "confidence":
            result.add(i)
        expected = expected + [row["target"]]
    return result


def propose(net, key, rows, *, lead):
    import mlx.core as mx
    import numpy as np

    from .internal_debug import log_odds
    from .shared_projection import proposals, solve

    dependent = dependent_guards(rows)
    repairs = [(r["x"], r["target"], ()) for r in rows if r["repair"]]
    guards = [
        r["x"] for i, r in enumerate(rows) if not r["repair"] and i not in dependent
    ]
    if not dependent:
        return proposals(net, key, repairs, guards, lead=lead)
    if not guards:
        raise ArithmeticError("missing independent protection")
    if (
        not net.analysis
        or key not in net.candidates
        or not np.isfinite(lead)
        or lead <= 0
    ):
        raise ValueError("invalid guarded projection")
    (node,) = [n for n in net.graph.nodes if n.family and n.tensors[0] == key]
    (source,) = node.inputs
    anchors = []

    def observe(n, x):
        if n.name == source:
            anchors.append(np.asarray(x[0]))

    for prompt in guards:
        net.logits({}, prompt, observe)
    if len(anchors) != len(guards):
        raise ValueError("missing protection evidence")
    anchors = np.concatenate(anchors)
    base = net.w[key]
    gradients = []
    bounds = []
    seen = set()

    def constrain(row, suffix):
        x, target = row["x"], row["target"]
        if tuple(x) in seen:
            raise ValueError("duplicate training decision")
        seen.add(tuple(x))

        def margin(matrix):
            z = net.logits({key: matrix}, x)
            if type(target) is not int or not 0 <= target < z.size:
                raise ValueError("invalid target")
            return z[target] - mx.max(mx.where(mx.arange(z.size) == target, -mx.inf, z))

        def confidence(matrix):
            return log_odds(net.logits({key: matrix}, x), target)

        for fn in (margin, confidence) if suffix else (margin,):
            value, gradient = mx.value_and_grad(fn)(base)
            mx.eval(value, gradient)
            gradients.append(np.asarray(gradient))
            # Preserve both current margin and confidence to first order.
            bounds.append(0.0 if suffix else lead - float(value.item()))

    for i, row in enumerate(rows):
        if row["repair"] or i in dependent:
            constrain(row, i in dependent)
    delta, report = solve(gradients, np.asarray(bounds), anchors)
    realized = (np.asarray(base) + delta) - np.asarray(base)
    drift = float(np.max(np.abs(anchors @ realized.T)))
    if not np.isfinite(drift) or drift > 1e-5:
        raise ArithmeticError("rounded update exceeds protected input tolerance")
    report.update(
        rounded_drift=drift, dependent_guards=len(dependent), decisions=len(repairs)
    )
    return delta, report
