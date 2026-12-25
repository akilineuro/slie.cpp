"""Offline joint first-order planning. No weight gradient or delta matrix is formed."""

import numpy as np

LIMIT = 131072


def check_budget(budget):
    if type(budget) is not int or not 0 < budget <= LIMIT:
        raise ValueError("invalid aggregate factor budget")


def payload(parent, layout, edits, budget):
    """Encode rank-major FP32 input and output factors bound to the native graph."""
    check_budget(budget)
    if not edits or not edits.keys() <= layout.computation_graph().candidates.keys():
        raise ValueError("unsupported projection factors")
    data = bytearray(f"SLIE_FACTORS_V1 {parent} {len(edits)}\n".encode())
    for key, block in sorted(edits.items()):
        width, rows = layout.tensors[key].shape[:2]
        if (
            block.dtype != np.dtype("<f4")
            or block.ndim != 2
            or not 0 < len(block) <= min(width, rows)
            or block.shape[1] != width + rows
            or block.size > budget
            or not np.isfinite(block).all()
        ):
            raise ValueError("invalid projection factor block")
        data.extend(f"{key} {len(block)}\n".encode())
        data.extend(block.tobytes())
        data.extend(b"\n")
        budget -= block.size
    return data


def factor_logits(net, tokens, edits):
    """Replay the finite correction on every token without expanding a weight delta."""
    from mlx import core as mx

    if not edits or not edits.keys() <= net.candidates.keys():
        raise ValueError("unsupported factor keys")
    factors = {}
    for key, block in edits.items():
        rows, width = net.candidates[key].shape
        if (
            block.dtype != np.dtype("<f4")
            or block.ndim != 2
            or not 0 < len(block) <= min(width, rows)
            or block.shape[1] != width + rows
            or not np.isfinite(block).all()
        ):
            raise ValueError("invalid projection factors")
        factors[key] = mx.array(block[:, :width]), mx.array(block[:, width:])
    return net.logits({}, tokens, _projection_factors=factors)


def _parts(net, contrast, keys):
    from .gradient_geometry import margin_factors

    tokens, target, rival = contrast
    return margin_factors(
        net, {"x": tokens, "target": target, "repair": True}, keys=keys, rival=rival
    )


def basis(net, direct, budget):
    """Rank one token outer product per projection by squared norm per stored scalar."""
    check_budget(budget)
    best = {}
    peak = 0
    for i, row in enumerate(direct):
        parts = _parts(net, row, net.graph.candidates)
        peak = max(peak, sum(a.nbytes for pair in parts.values() for a in pair))
        for key, (x, y) in parts.items():
            cost = x.shape[1] + y.shape[1]
            if cost > budget:
                continue
            energy = np.linalg.norm(np.asarray(x), axis=1) * np.linalg.norm(
                np.asarray(y), axis=1
            )
            j = int(energy.argmax())
            score = float(energy[j]) ** 2 / cost
            if not np.isfinite(score):
                raise ArithmeticError("nonfinite projection sensitivity")
            if score > best.get(key, (0,))[0]:
                best[key] = (score, i, j, cost)
        del parts
    selected = {}
    for key in sorted(best, key=lambda k: (-best[k][0], k)):
        _, i, j, cost = best[key]
        if cost <= budget:
            selected.setdefault(i, {})[key] = j
            budget -= cost
    # Recompute only winners. Never retain every candidate as an edit.
    result = {}
    for i, positions in selected.items():
        parts = _parts(net, direct[i], positions)
        for key, j in positions.items():
            x, y = (np.asarray(a)[j] for a in parts[key])
            result[key] = np.concatenate(
                (x / np.linalg.norm(x), y / np.linalg.norm(y))
            ).astype("<f4")[None, :]
        del parts
    if len(result) < 2:
        raise ValueError("no joint basis within budget")
    return result, peak


def sensitivity(net, row, edits):
    """Contract dy.T @ x with output.T @ input using only token-by-rank products."""
    parts = _parts(net, row, edits)
    terms = []
    for key, block in edits.items():
        x, y = (np.asarray(a, dtype=np.float64) for a in parts[key])
        a, b = np.split(block, [x.shape[1]], axis=1)
        terms.append(np.sum((x @ a.T) * (y @ b.T)))
    return np.array(terms)


def solve(jacobian, repairs):
    """Find one minimum-norm joint direction with zero first-order guard drift."""
    if (
        jacobian.ndim != 2
        or not 0 < repairs < len(jacobian)
        or not np.isfinite(jacobian).all()
    ):
        raise ValueError("invalid sensitivity matrix")
    target = (np.arange(len(jacobian)) < repairs).astype(float)
    coeff = np.linalg.lstsq(jacobian, target, rcond=1e-7)[0]
    if not np.allclose(jacobian @ coeff, target, atol=1e-7, rtol=0):
        raise ValueError("incompatible protection constraints")
    return coeff / np.linalg.norm(coeff)


def plan(net, direct, guards, transfer, *, budget, scale):
    """Generate one diagnostic direction before evaluating reserved planning contrasts."""
    if not direct or not guards or not transfer or not np.isfinite(scale) or scale <= 0:
        raise ValueError("expected disjoint planning roles and positive scale")
    rows = [*direct, *guards, *transfer]
    if len({tuple(r[0]) for r in rows}) != len(rows):
        raise ValueError("planning input overlap")
    edits, peak = basis(net, direct, budget)
    jac = np.stack([sensitivity(net, r, edits) for r in [*direct, *guards]])
    coeff = solve(jac, len(direct))
    for (name, block), weight in zip(edits.items(), coeff, strict=True):
        block[:, net.candidates[name].shape[1] :] *= scale * weight
    # Measure the rounded factors. Transfer never participates in the solve.
    predicted = np.array([sensitivity(net, r, edits).sum() for r in rows])
    if not np.isfinite(predicted).all() or not (predicted[: len(direct)] > 0).all():
        raise ValueError("unstable factor direction")
    return edits, {
        "factor_elements": sum(x.size for x in edits.values()),
        "jacobian_bytes": jac.nbytes,
        "peak_selection_feature_bytes": peak,
        "direct": predicted[: len(direct)].tolist(),
        "guards": predicted[len(direct) : len(jac)].tolist(),
        "transfer": predicted[len(jac) :].tolist(),
    }


def native_veto(records):
    """Reject unsupported offline proposals. Passing never grants release approval.

    Each row carries role, prefix flag, target and original/edited native triples
    (winner id, paired gap, strongest gap). Only the strongest gap determines wins.
    """
    gains = {
        (role, prefix): 0
        for role in ("direct", "transfer", "guards")
        for prefix in (False, True)
    }
    seen = set()
    reasons = []
    for i, (role, prefix, target, before, after) in enumerate(records):
        key = role, prefix
        if (
            type(prefix) is not bool
            or key not in gains
            or type(target) is not int
            or target < 0
        ):
            raise ValueError("invalid native case")
        seen.add(key)
        for winner, pair, gap in (before, after):
            if (
                type(winner) is not int
                or winner < 0
                or not np.isfinite([pair, gap]).all()
                or gap > pair + 1e-6
                or gap == 0
                or (winner == target) != (gap > 0)
            ):
                raise ValueError("ambiguous native decision")
        if before[0] == target and after[0] != target:
            reasons.append(f"lost answer {i}")
        if role == "guards":
            if before[0] != after[0] or after[2] < before[2]:
                reasons.append(f"guard drift {i}")
        elif before[0] != target and after[0] == target:
            gains[key] += 1
    if seen != set(gains):
        raise ValueError("incomplete native roles or contexts")
    for (role, prefix), count in gains.items():
        if role != "guards" and count == 0:
            reasons.append(f"no {role} gain with prefix={prefix}")
    return reasons
