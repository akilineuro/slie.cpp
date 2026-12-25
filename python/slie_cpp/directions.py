"""Sparse offline edit effects through the debugger's validated graph."""

import mlx.core as mx
import numpy as np

from slie_cpp.isolation import basis, remove_shared


class EditSpace:
    def __init__(self, net, masks):
        if not masks or not masks.keys() <= net.candidates.keys():
            raise ValueError("unknown matrix")
        self.net = net
        self.indices = {}
        self.weights = {}
        self.size = 0
        for key, values in masks.items():
            w = net.candidates[key]
            idx = np.asarray(values)
            if (
                idx.ndim != 1
                or idx.dtype.kind not in "iu"
                or not len(idx)
                or idx.min() < 0
                or idx.max() >= w.size
                or len(np.unique(idx)) != len(idx)
                or w.size > 2**31 - 1
            ):
                raise ValueError("invalid coordinates")
            self.indices[key] = mx.array(idx, dtype=mx.int32)
            self.weights[key] = w
            self.size += len(idx)

    def expand(self, delta):
        values = np.asarray(delta, dtype=np.float32)
        if values.shape != (self.size,) or not np.isfinite(values).all():
            raise ValueError("invalid edit")
        start = 0
        out = {}
        for key, index in self.indices.items():
            w = self.weights[key]
            update = mx.array(values[start : start + index.size])
            out[key] = mx.zeros_like(w).flatten().at[index].add(update).reshape(w.shape)
            start += index.size
        mx.eval(out)
        return out

    def derivative(self, tokens, tangent):
        if list(tangent) != list(self.weights):
            raise ValueError("inconsistent tangent")

        def fn(*params):
            return self.net.logits(dict(zip(self.weights, params, strict=True)), tokens)

        # MLX vector attention on Metal lacks the logsumexp needed for some lengths.
        with mx.stream(mx.cpu):
            (before,), (change,) = mx.jvp(
                fn, list(self.weights.values()), list(tangent.values())
            )
            mx.eval(before, change)
        return np.asarray(before), np.asarray(change)

    def contrasts(self, tokens, logits, competitors=2):
        """Choose the native winner and nearest rivals without supplied answers."""
        scores = np.asarray(logits)
        if (
            scores.ndim != 1
            or type(competitors) is not int
            or not 0 < competitors < len(scores)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("invalid calibration logits")
        best = np.argsort(-scores, kind="stable")[: competitors + 1].tolist()
        yield from self.margin_gradients(tokens, best[0], best[1:])

    def margin_gradients(self, tokens, winner, rivals):
        """Differentiate native winner margins, including newly predicted rivals."""
        if (
            not rivals
            or winner in rivals
            or len(set(rivals)) != len(rivals)
            or any(type(i) is not int or i < 0 for i in (winner, *rivals))
        ):
            raise ValueError("invalid rivals")
        for i in rivals:

            def gap(w, i=i):
                z = self.net.logits(w, tokens)
                return z[winner] - z[i]

            with mx.stream(mx.cpu):
                grad = mx.grad(gap)(self.weights)
                row = mx.concatenate(
                    [grad[k].flatten()[idx] for k, idx in self.indices.items()]
                )
                mx.eval(row)
            yield np.asarray(row)


def project(delta, gradients):
    """Keep only the component orthogonal to the native margin gradients."""
    v = np.asarray(delta, dtype=float)
    rows = np.asarray(gradients, dtype=float)
    if (
        v.ndim != 1
        or rows.ndim != 2
        or rows.shape[1] != len(v)
        or not np.isfinite(v).all()
        or not np.linalg.norm(v)
    ):
        raise ValueError("invalid direction")
    q = basis(rows)
    reduced = remove_shared(v, q)
    residual = float(np.linalg.norm(q @ reduced) / np.linalg.norm(v))
    if not np.isfinite(reduced).all() or not residual <= 1e-6:
        raise ArithmeticError("projection failed")
    return reduced, {
        "rank": len(q),
        "constraints": len(rows),
        "relative_residual": residual,
        "norm_fraction": float(np.linalg.norm(reduced) / np.linalg.norm(v)),
    }


def protect_decisions(delta, gradients, gaps):
    """Nearest edit retaining at least half the native lead in each linearized margin.

    Solve the nonnegative dual by cyclic coordinate descent (Hildreth's method).
    Certify primal feasibility and complementary slackness before returning.
    """
    v = np.asarray(delta, dtype=float)
    rows = np.asarray(gradients, dtype=float)
    margins = np.asarray(gaps, dtype=float)
    if (
        v.ndim != 1
        or not v.size
        or rows.ndim != 2
        or not len(rows)
        or rows.shape[1] != v.size
        or margins.shape != (len(rows),)
        or not all(np.isfinite(x).all() for x in (v, rows, margins))
        or (margins < 0).any()
    ):
        raise ValueError("invalid decision constraints")
    norm = float(np.linalg.norm(v))
    lengths = np.linalg.norm(rows, axis=1)
    if not np.isfinite(norm) or not norm or not np.isfinite(lengths).all():
        raise ValueError("invalid direction magnitude")
    from slie_cpp.halfspaces import project_rows

    result, info = project_rows(v, rows, -0.5 * margins)
    info["norm_fraction"] = float(np.linalg.norm(result) / norm)
    return result, info


def revise_decisions(delta, gradients, parent_gaps, candidate_gaps):
    """Reconcile candidate derivatives with observed native drift, then project once.

    The least-change secant update adjusts only the component parallel to
    the proposal. Orthogonal derivatives still come from the candidate.
    """
    step = np.asarray(delta, dtype=float)
    jac = np.asarray(gradients, dtype=float)
    before = np.asarray(parent_gaps, dtype=float)
    after = np.asarray(candidate_gaps, dtype=float)
    if (
        step.ndim != 1
        or not step.size
        or jac.ndim != 2
        or jac.shape[1] != step.size
        or not len(jac)
        or before.shape != (len(jac),)
        or after.shape != before.shape
        or not all(np.isfinite(a).all() for a in (step, jac, before, after))
        or (before < 0).any()
    ):
        raise ValueError("invalid native revision inputs")
    length = float(step @ step)
    if not 0 < length < float("inf"):
        raise ValueError("invalid proposal magnitude")
    drift = after - before
    residual = drift - jac @ step
    constrained = jac + np.outer(residual / length, step)
    if not np.isfinite(constrained).all() or not np.allclose(
        constrained @ step, drift, atol=1e-9, rtol=1e-9
    ):
        raise ArithmeticError("inconsistent native secant")
    revised, stats = protect_decisions(step, constrained, before)
    # Certify the serialized coordinate values, including the norm bound.
    stored = revised.astype("<f4")
    if stored.astype(float) @ stored.astype(float) > length:
        stored *= np.float32(1 - np.finfo(np.float32).eps)
    values = stored.astype(float)
    clearance = 0.5 * before + constrained @ values
    tolerance = 2e-7 * np.linalg.norm(constrained, axis=1) * np.sqrt(length)
    if (
        not np.isfinite(clearance).all()
        or np.any(clearance < -tolerance)
        or not 0 < values @ values <= length
    ):
        raise ArithmeticError("invalid serialized revision")
    return stored, {
        **stats,
        "changed_winner_constraints": int(np.sum(after < 0)),
        "max_derivative_discrepancy": float(np.max(np.abs(residual))),
        "stored_min_clearance": float(clearance.min()),
        "norm_fraction": float(np.sqrt((values @ values) / length)),
        "relative_correction": float(np.linalg.norm(values - step) / np.sqrt(length)),
    }
